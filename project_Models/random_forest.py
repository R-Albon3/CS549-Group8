import sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission

#Get time of day from each timestamp in the dataset
def get_hours(timestamps):
    #Convert timestamps to hours -> convert to integers -> extract each hour of the day
    hours = np.astype(timestamps, "datetime64[h]")
    hours = np.astype(hours, int)

    return hours % 24

#Prepare data for random forest
def prepare_data(X, Y, valid_mask):
    #Transpose and reshape to combine the samples and sensors
    X = np.reshape(np.transpose(X, (0, 2, 1)), (-1, 12))
    Y = np.reshape(np.transpose(Y, (0, 2, 1)), (-1, 12))
    #Reshape valid_mask to fit new format -> apply to X & Y
    valid_mask = np.reshape(valid_mask, -1)
    X = X[valid_mask]
    Y = Y[valid_mask]

    return X, Y

#Train a model for each hour of the day
def train_hourly(X_train, Y_train, valid_mask, hours):
    models = []
    #Iterate through each hour -> select corresponding samples -> prepare data -> train and store model
    for hour in range(24):
        rows = np.where(hours == hour)[0]
        X, Y = prepare_data(X_train[rows], Y_train[rows], valid_mask[rows])
        #Configure RandomForest parameters
        model = RandomForestRegressor(n_estimators=10, max_depth=10, n_jobs=-1, random_state=1)
        model.fit(X, Y)
        models.append(model)

    return models

#Generate predictions using the 24 trained models
def predict_hourly(models, X, valid_mask, hours):
    #Get dataset dimensions -> initialize predictions array with 0s
    num_samples, _, num_sensors = np.shape(X)
    predictions = np.zeros((num_samples, 12, num_sensors))

    for hour in range(24):
        #Select corresponding samples and their valid_mask
        rows = np.where(hours == hour)[0]
        X_hourly = X[rows]
        hourly_mask = valid_mask[rows]

        #Transpose and reshape to combine samples and sensors
        X_hourly = np.reshape(np.transpose(X_hourly, (0, 2, 1)), (-1, 12))
        hourly_mask = np.reshape(hourly_mask, -1)

        #Initialize hourly predictions array with 0s
        hourly_predictions = np.zeros((len(X_hourly), 12))

        #Generate predictions for valid observations using the corresponding hourly model
        if np.any(hourly_mask):
            hourly_predictions[hourly_mask] = models[hour].predict(X_hourly[hourly_mask])

        #Reshape and transpose predictions to original dimensions
        hourly_predictions = np.reshape(hourly_predictions, (-1, num_sensors, 12))
        hourly_predictions = np.transpose(hourly_predictions, (0, 2, 1))

        #Store hourly predictions in their original positions
        predictions[rows] = hourly_predictions

    return predictions

#Tweaked main function from baseline example
def main() -> None:
    print("Hourly Random Forest\n")

    train = load_split("train")
    train_hours = get_hours(train["timestamps"])
    models = train_hourly(train["X"], train["Y"], train["valid_mask"], train_hours)
    print(f"Fitted {len(models)} independent random forest models (one per hour).")

    val = load_split("validation")
    val_hours = get_hours(val["timestamps"])
    val_pred = predict_hourly(models, val["X"], val["valid_mask"], val_hours)
    print("\nValidation performance:")
    evaluate_predictions(val_pred)

    test = load_split("test_features")
    test_hours = get_hours(test["timestamps"])
    test_pred = predict_hourly(models, test["X"], test["valid_mask"], test_hours)
    build_submission(test_pred, out_path="hourly_random_forest_submission.csv")

if __name__ == "__main__":
    main()