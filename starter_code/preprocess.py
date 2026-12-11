"""prepare traffic data for the models"""

import numpy as np


def get_hours(timestamps: np.ndarray) -> np.ndarray:
    """get the forecast hour"""
    # hours repeat from zero to twenty three each day
    return timestamps.astype("datetime64[h]").astype(np.int64) % 24


def prepare_inputs(X: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """put each valid sensor window on its own row"""
    # move sensors beside samples so the mask selects complete windows
    inputs = X.transpose(0, 2, 1)[valid_mask]
    # stop if a retained window still has missing or infinite values
    if not np.isfinite(inputs).all():
        raise ValueError("Non-finite values found in masked-in input windows.")
    return inputs


def prepare_supervised(
    X: np.ndarray, Y: np.ndarray, valid_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """use the same mask for inputs and targets"""
    inputs = prepare_inputs(X, valid_mask)
    # select targets in the same order as their input windows
    targets = Y.transpose(0, 2, 1)[valid_mask]
    if not np.isfinite(targets).all():
        raise ValueError("Non-finite values found in masked-in target windows.")
    return inputs, targets


def fit_standardizer(values: np.ndarray) -> tuple[float, float]:
    """get the mean and spread from training data"""
    if values.size == 0:
        raise ValueError("Cannot fit a standardizer without valid training values.")
    # use extra precision when averaging millions of readings
    mean = float(np.mean(values, dtype=np.float64))
    std = float(np.std(values, dtype=np.float64))
    # avoid division by zero when all training values are equal
    if std == 0.0:
        std = 1.0
    return mean, std


def standardize(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    """scale with the training mean and standard deviation"""
    return (values - mean) / std


def unstandardize(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    """convert back to mph"""
    return values * std + mean


def restore_predictions(
    model_predictions: np.ndarray, valid_mask: np.ndarray
) -> np.ndarray:
    """put forecasts back in sample time sensor order"""
    n_samples, n_sensors = valid_mask.shape
    n_steps = model_predictions.shape[1]
    # leave skipped windows at zero
    predictions = np.zeros((n_samples, n_sensors, n_steps), dtype=np.float64)
    # put each valid forecast back at its original position
    predictions[valid_mask] = model_predictions
    # evaluation expects samples then forecast steps then sensors
    return predictions.transpose(0, 2, 1)
