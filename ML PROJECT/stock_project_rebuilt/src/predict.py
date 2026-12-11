import numpy as np


def forecast_next_day(model, latest_features, latest_close):
    predicted_return = float(model.predict(latest_features)[0])
    predicted_close = float(latest_close * (1 + predicted_return))
    if predicted_return > 0.001:
        trend = "Bullish"
    elif predicted_return < -0.001:
        trend = "Bearish"
    else:
        trend = "Neutral"
    return predicted_return, predicted_close, trend
