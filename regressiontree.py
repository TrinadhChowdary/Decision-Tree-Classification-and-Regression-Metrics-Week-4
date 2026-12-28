
# regression_metrics.py

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def calculate_regression_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    # Check empty inputs
    if actual.size == 0 or predicted.size == 0:
        raise ValueError("Input arrays cannot be empty.")

    # Check matching lengths
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must have the same shape.")

    # Check invalid numerical values
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Inputs must contain only finite numbers.")

    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)

    # R2 requires at least two samples
    if len(actual) >= 2:
        r2 = r2_score(actual, predicted)
    else:
        r2 = None

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


# --------------------------------------------------
# Small Numeric Example
# --------------------------------------------------

actual_values = [100, 150, 200, 250, 300]

predicted_values = [110, 140, 190, 260, 290]

results = calculate_regression_metrics(
    actual_values,
    predicted_values
)

print("REGRESSION METRICS")
print("------------------")

for metric, value in results.items():

    if value is None:
        print(f"{metric}: Not defined")
    else:
        print(f"{metric}: {value:.4f}")

print("\nObservation:")
print("MAE represents the average absolute prediction error.")
print("RMSE gives more weight to larger prediction errors.")
print("R2 indicates how well the predictions explain the actual values.")
