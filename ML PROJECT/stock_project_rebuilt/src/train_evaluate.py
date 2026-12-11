import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .models import get_models


def directional_accuracy(y_true, y_pred):
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)) * 100)


def train_and_evaluate(X, y, close, test_size=0.2, random_state=42):
    split = int(len(X) * (1 - test_size))
    if split < 50 or len(X) - split < 10:
        raise ValueError("Not enough usable rows. Use a longer date range or smaller test size.")
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    close_test = close.iloc[split:]
    rows, fitted = [], {}
    # Naive baseline: predicted return is zero, so tomorrow equals today's close.
    rows.append({"Model": "Naive (0% return)", "MAE": mean_absolute_error(y_test, np.zeros(len(y_test))),
                 "RMSE": np.sqrt(mean_squared_error(y_test, np.zeros(len(y_test)))),
                 "R2": r2_score(y_test, np.zeros(len(y_test))),
                 "Directional Accuracy (%)": directional_accuracy(y_test, np.zeros(len(y_test)))})
    for name, model in get_models(random_state).items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({"Model": name, "MAE": mean_absolute_error(y_test, pred),
                     "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                     "R2": r2_score(y_test, pred),
                     "Directional Accuracy (%)": directional_accuracy(y_test, pred)})
        fitted[name] = model
    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    model_rows = results[results.Model != "Naive (0% return)"]
    best_name = model_rows.iloc[0]["Model"]
    predictions = pd.DataFrame({"actual_return": y_test, "predicted_return": fitted[best_name].predict(X_test),
                                "actual_close_next": close_test * (1 + y_test),
                                "predicted_close_next": close_test * (1 + fitted[best_name].predict(X_test)),
                                "close_today": close_test})
    # Refit the selected model on all valid rows for the live next-day forecast.
    production_model = clone(get_models(random_state)[best_name])
    production_model.fit(X, y)
    return results, predictions, best_name, production_model, fitted
