"""CNN-LSTM deep learning model.

Approach: the LSTM model from lstm.py with a 1-D convolution added in front of
the recurrent layer. The convolution looks at short stretches of consecutive
speed readings (kernel size 3) and produces 128 learned features per time
step, which the LSTM then reads in order. The LSTM's final hidden state is
passed through a linear layer that outputs all 12 future speeds at once.

Architecture: Conv1d(1 -> 128, kernel 3) -> ReLU -> LSTM(128 -> 64)
-> Linear(64, 12).

Preprocessing: identical to lstm.py. Speeds are standardized using training
statistics and predictions are converted back to mph before scoring.

Training: L1 loss (equivalent to MAE, the competition metric) on the
standardized speeds, Adam optimizer, 20 epochs, batch size 4096, seed 1.

Limitations: like lstm.py, one model is shared by all sensors and hours, and
it uses no time-of-day or neighbouring-sensor information.

Run from the project root:  python project_Models/cnn_lstm.py   (requires PyTorch)
Saves the validation MAE for the comparison chart (see VISUALIZATION.md).
Also writes submission.csv.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split
from starter_code.preprocess import (
    fit_standardizer,
    prepare_inputs,
    prepare_supervised,
    restore_predictions,
    standardize,
    unstandardize,
)
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission
from plot_validation import save_validation_score

# Add CNN layer to the original LSTM model (see lstm.py): the convolution
# learns local speed patterns before the recurrent layer
class CNNLSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=96,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        self.output_layer = nn.Sequential(
            nn.Linear(96, 96),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(96, 12),
        )

    def forward(self, X):
        # the convolution expects channels before time steps
        X = X.transpose(1, 2)
        X = self.cnn(X)
        X = X.transpose(1, 2)

        output, _ = self.lstm(X)
        # use the last hidden state to predict all twelve future speeds
        return self.output_layer(output[:, -1, :])


def prepare_data(X, Y, valid_mask):
    inputs, targets = prepare_supervised(X, Y, valid_mask)
    # fit scaling on training inputs only
    mean, std = fit_standardizer(inputs)
    inputs = standardize(inputs, mean, std).astype(np.float32, copy=False)
    # targets use the same training scale as the inputs
    targets = standardize(targets, mean, std).astype(np.float32, copy=False)
    # each time step contains one speed feature
    return inputs[..., np.newaxis], targets, mean, std


def train_model(X_train, Y_train, valid_mask, epochs=3, batch_size=32768, seed=1):
    torch.manual_seed(seed)
    X, Y, mean, std = prepare_data(X_train, Y_train, valid_mask)

    # keep the full dataset on cpu
    X_tensor = torch.from_numpy(X)
    Y_tensor = torch.from_numpy(Y)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNLSTMModel().to(device)
    # minimize mean absolute error on the scaled speeds
    loss_function = nn.L1Loss()
    optimizer_adam = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    generator = torch.Generator().manual_seed(seed)

    model.train()
    num_rows = len(X_tensor)

    for epoch in range(epochs):
        running_loss = 0.0
        # shuffle windows and keep readings in order
        perm = torch.randperm(num_rows, generator=generator)

        for i in range(0, num_rows, batch_size):
            idx = perm[i:i + batch_size]
            X_batch = X_tensor[idx].to(device)
            Y_batch = Y_tensor[idx].to(device)

            predictions = model(X_batch)
            loss = loss_function(predictions, Y_batch)

            # clear old gradients before updating the model
            optimizer_adam.zero_grad()
            loss.backward()
            optimizer_adam.step()

            running_loss += loss.item() * len(idx)

        avg_scaled_loss = running_loss / num_rows
        # convert the average training loss back to mph
        avg_mph_mae = avg_scaled_loss * std
        print(f"Epoch {epoch + 1}: Loss (scaled): {avg_scaled_loss:>7f} | MAE (mph): {avg_mph_mae:>7.4f}")

    return model, mean, std


def predict_model(model, X, valid_mask, mean, std, batch_size=2048):
    if not valid_mask.any():
        return np.zeros((X.shape[0], 12, X.shape[2]), dtype=np.float64)

    inputs = prepare_inputs(X, valid_mask)
    # reuse training statistics for validation and test windows
    inputs = standardize(inputs, mean, std).astype(np.float32, copy=False)
    device = next(model.parameters()).device
    model.eval()

    preds_list = []
    # predict in batches without storing gradients
    with torch.no_grad():
        for i in range(0, len(inputs), batch_size):
            X_batch = torch.from_numpy(inputs[i:i + batch_size, :, np.newaxis]).to(device)
            preds_list.append(model(X_batch).cpu().numpy())

    # restore mph before scoring and creating the submission
    valid_predictions = unstandardize(np.concatenate(preds_list, axis=0), mean, std)
    return restore_predictions(valid_predictions, valid_mask)


def main() -> None:
    print("CNN-LSTM\n")

    train = load_split("train")
    model, mean, std = train_model(train["X"], train["Y"], train["valid_mask"])
    print("CNN-LSTM model training complete.")

    val = load_split("validation")
    val_pred = predict_model(model, val["X"], val["valid_mask"], mean, std)
    print("\nValidation performance:")
    # record the masked validation error for the comparison chart
    metrics = evaluate_predictions(val_pred)
    save_validation_score("cnn_lstm", metrics)

    test = load_split("test_features")
    test_pred = predict_model(model, test["X"], test["valid_mask"], mean, std)
    build_submission(test_pred, out_path="submission.csv")


if __name__ == "__main__":
    main()
