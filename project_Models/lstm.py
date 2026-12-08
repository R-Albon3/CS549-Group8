import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission

#Define LSTM model
class LSTMModel(nn.Module):
    #Initialize LSTM and output layers
    def __init__(self):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=64, batch_first=True)
        self.output_layer = nn.Linear(64, 12)
    #Perform forward propagation and generate predictions
    def forward(self, X):
        output, _ = self.lstm(X)
        output = self.output_layer(output[:, -1, :])

        return output


#Prepare data for LSTM
def prepare_data(X, Y, valid_mask):
    #Transpose and reshape to match LSTM dimensions
    X = np.reshape(np.transpose(X, (0, 2, 1)), (-1, 12, 1))
    Y = np.reshape(np.transpose(Y, (0, 2, 1)), (-1, 12))

    #Reshape valid_mask to fit new format -> apply to X & Y
    valid_mask = np.reshape(valid_mask, -1)
    X = X[valid_mask]
    Y = Y[valid_mask]

    return X, Y


#Train LSTM model
def train_model(X_train, Y_train, valid_mask):
    X, Y = prepare_data(X_train, Y_train, valid_mask)

    #Convert Numpy arrays to PyTorch tensors
    X = torch.from_numpy(X)
    Y = torch.from_numpy(Y)

    #Initialize model -> loss function -> optimizer
    model = LSTMModel()
    loss_function = nn.L1Loss()
    optimizer_adam = torch.optim.Adam(model.parameters())
    #Set batch size
    batch_size = 1024

    for epoch in range(5):
        running_loss = 0

        #Iterate through training data using batch_size
        for i in range(0, len(X), batch_size):
            X_batch = X[i:i + batch_size]
            Y_batch = Y[i:i + batch_size]

            #Generate predictions -> calculate loss
            predictions = model(X_batch)
            loss = loss_function(predictions, Y_batch)

            #Reset gradients -> backpropagate -> update parameters
            optimizer_adam.zero_grad()
            loss.backward()
            optimizer_adam.step()

            running_loss += loss.item() * len(X_batch)

        print(f"Epoch {epoch+1}: Loss: {running_loss / len(X):>7f}")

    return model


#Generate predictions using the trained LSTM model
def predict_model(model, X, valid_mask):
    #Get dataset dimensions
    num_samples, _, num_sensors = np.shape(X)

    #Transpose and reshape to combine samples and sensors
    X = np.reshape(np.transpose(X, (0, 2, 1)), (-1, 12, 1))
    valid_mask = np.reshape(valid_mask, -1)

    #Initialize predictions array with 0s
    predictions = np.zeros((len(X), 12))

    #Filter valid samples and convert to PyTorch tensors -> switch model to evaluation mode
    X = torch.from_numpy(X[valid_mask])
    model.eval()

    #Generate predictions for valid observations -> store in corresponding positions
    with torch.no_grad():
        valid_predictions = model(X)
        predictions[valid_mask] = valid_predictions

    #Reshape and transpose predictions to original dimensions
    predictions = np.reshape(predictions, (num_samples, num_sensors, 12))
    predictions = np.transpose(predictions, (0, 2, 1))

    return predictions


#Tweaked main function from baseline example
def main() -> None:
    print("LSTM\n")

    train = load_split("train")
    model = train_model(train["X"], train["Y"], train["valid_mask"])
    print("LSTM model training complete.")

    val = load_split("validation")
    val_pred = predict_model(model, val["X"], val["valid_mask"])
    print("\nValidation performance:")
    evaluate_predictions(val_pred)

    test = load_split("test_features")
    test_pred = predict_model(model, test["X"], test["valid_mask"])
    build_submission(test_pred, out_path="lstm_submission.csv")


if __name__ == "__main__":
    main()