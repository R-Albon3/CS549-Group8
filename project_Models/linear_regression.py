"""Hourly linear regression baseline.

Approach: 24 independent scikit-learn LinearRegression models, one for each
hour of the day (0-23) of the forecast origin. Traffic behaves differently at
rush hour than overnight, so each hour gets its own set of coefficients.

Data layout: every valid (sample, sensor) pair becomes one training row. The
input is that sensor's 12 past speeds (60 min) and the output is its next 12
speeds (60 min), so each model is multi-output (12 targets). Windows where
valid_mask is False are excluded from training and are not scored.

Limitations: all 207 sensors are pooled into the same model and no sensor id
or neighbouring-sensor information is used, so the model cannot learn
sensor-specific or spatial behaviour.

Run from the project root:  python project_Models/linear_regression.py
Saves the validation MAE for the comparison chart (see VISUALIZATION.md).
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split
from starter_code.preprocess import prepare_supervised as prepare_data
from starter_code.preprocess import get_hours, prepare_inputs, restore_predictions
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission
from plot_validation import save_validation_score

# fit one model per hour
def train_hourly(X_train, Y_train, valid_mask, hours):
    models = []
    for hour in range(24):
        rows = np.where(hours == hour)[0]
        # each valid sensor window becomes one training row
        X, Y = prepare_data(X_train[rows], Y_train[rows], valid_mask[rows])
        model = LinearRegression()
        # learn all twelve future speeds from the twelve past readings
        model.fit(X, Y)
        models.append(model)

    return models

def predict_hourly(models, X, valid_mask, hours):
    num_samples, _, num_sensors = np.shape(X)
    # keep the original sample and sensor positions for evaluation
    predictions = np.zeros((num_samples, 12, num_sensors))

    for hour in range(24):
        rows = np.where(hours == hour)[0]
        hourly_mask = valid_mask[rows]
        # use the model for this forecast hour on valid windows
        if hourly_mask.any():
            inputs = prepare_inputs(X[rows], hourly_mask)
            predictions[rows] = restore_predictions(models[hour].predict(inputs), hourly_mask)

    return predictions

def main() -> None:
    print("Hourly Linear Regression\n")

    train = load_split("train")
    train_hours = get_hours(train["timestamps"])
    models = train_hourly(train["X"], train["Y"], train["valid_mask"], train_hours)
    print(f"Fitted {len(models)} independent linear regression models (one per hour).")

    val = load_split("validation")
    val_hours = get_hours(val["timestamps"])
    val_pred = predict_hourly(models, val["X"], val["valid_mask"], val_hours)
    print("\nValidation performance:")
    # record the masked validation error for the comparison chart
    metrics = evaluate_predictions(val_pred)
    save_validation_score("linear_regression", metrics)

    test = load_split("test_features")
    test_hours = get_hours(test["timestamps"])
    test_pred = predict_hourly(models, test["X"], test["valid_mask"], test_hours)
    build_submission(test_pred, out_path="hourly_linear_regression_submission.csv")

if __name__ == "__main__":
    main()
