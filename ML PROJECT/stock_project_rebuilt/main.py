from pathlib import Path
import joblib
import pandas as pd
import config
from src.data_loader import load_stock_data
from src.features import make_features
from src.train_evaluate import train_and_evaluate
from src.plots import save_plots
from src.predict import forecast_next_day


def main():
    Path(config.DATA_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.MODELS_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.PLOTS_DIR).mkdir(parents=True, exist_ok=True)
    prices = load_stock_data(config.TICKER, config.START_DATE, config.END_DATE)
    X, y, close = make_features(prices)
    print(f"\nUsable observations: {len(X)} | Features: {X.shape[1]}")
    results, test_predictions, best_name, production_model, fitted_models = train_and_evaluate(
        X, y, close, config.TEST_SIZE, config.RANDOM_STATE
    )
    print("\nMODEL COMPARISON (chronological holdout test set)")
    print(results.to_string(index=False, formatters={
        "MAE": "{:.6f}".format, "RMSE": "{:.6f}".format,
        "R2": "{:.4f}".format, "Directional Accuracy (%)": "{:.2f}".format
    }))
    test_predictions.to_csv(f"{config.OUTPUT_DIR}/test_predictions.csv")
    results.to_csv(f"{config.OUTPUT_DIR}/model_comparison.csv", index=False)
    save_plots(test_predictions, best_name, production_model, X.columns, config.PLOTS_DIR)
    model_path = f"{config.MODELS_DIR}/best_model.joblib"
    joblib.dump({"model": production_model, "features": list(X.columns),
                 "ticker": config.TICKER, "model_name": best_name}, model_path)

    latest_X = X.iloc[[-1]]
    latest_close = float(close.iloc[-1])
    predicted_return, predicted_close, trend = forecast_next_day(production_model, latest_X, latest_close)
    print("\nNEXT TRADING DAY FORECAST (estimate, not financial advice)")
    print(f"Ticker: {config.TICKER}")
    print(f"Latest available close: {latest_close:.2f}")
    print(f"Predicted next-day return: {predicted_return * 100:.3f}%")
    print(f"Predicted next-day close: {predicted_close:.2f}")
    print(f"Trend signal (0.1% threshold): {trend}")
    print(f"Selected model: {best_name}")
    print(f"\nSaved model: {model_path}")
    print(f"Saved plots: {config.PLOTS_DIR}/")


if __name__ == "__main__":
    Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}")
        print("Check your internet connection, ticker in config.py, and installed requirements.")
        raise
