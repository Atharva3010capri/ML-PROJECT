from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from main import main as run_pipeline
from src.features import make_features
from src.predict import forecast_next_day

st.set_page_config(
    page_title="Stock Price Prediction Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Stock Price Prediction & Market Trend Analysis")
st.caption("Educational machine-learning dashboard | Predictions are estimates, not financial advice.")

TICKERS = {
    "Apple (AAPL)": "AAPL",
    "Microsoft (MSFT)": "MSFT",
    "Tesla (TSLA)": "TSLA",
    "Reliance Industries (RELIANCE.NS)": "RELIANCE.NS",
    "Tata Consultancy Services (TCS.NS)": "TCS.NS",
    "Infosys (INFY.NS)": "INFY.NS",
    "HDFC Bank (HDFCBANK.NS)": "HDFCBANK.NS",
    "State Bank of India (SBIN.NS)": "SBIN.NS",
}

with st.sidebar:
    st.header("Dashboard controls")
    selected_label = st.selectbox("Choose a stock", list(TICKERS.keys()))
    selected_ticker = TICKERS[selected_label]
    st.write(f"**Ticker:** `{selected_ticker}`")
    st.write(f"**Data starts:** `{config.START_DATE}`")
    run_button = st.button("Run analysis and forecast", type="primary", use_container_width=True)
    st.divider()
    st.caption("Selecting a stock and running analysis downloads its latest available Yahoo Finance data and retrains the models.")

if run_button:
    config.TICKER = selected_ticker
    try:
        with st.spinner(f"Downloading {selected_ticker} data, training models and preparing the forecast..."):
            run_pipeline()

            safe_ticker = selected_ticker.replace("^", "").replace(".", "_")
            raw_path = Path("data/raw") / f"{safe_ticker}.csv"
            raw_prices = pd.read_csv(raw_path, index_col=0, parse_dates=True)
            raw_prices.index.name = "Date"

            X, y, close = make_features(raw_prices)
            bundle = joblib.load(config.MODELS_DIR + "/best_model.joblib")
            model = bundle["model"]
            latest_features = X.iloc[[-1]][bundle["features"]]
            latest_close = float(close.iloc[-1])
            predicted_return, predicted_close, trend = forecast_next_day(
                model, latest_features, latest_close
            )

            comparison = pd.read_csv(Path(config.OUTPUT_DIR) / "model_comparison.csv")
            test_predictions = pd.read_csv(
                Path(config.OUTPUT_DIR) / "test_predictions.csv", index_col=0, parse_dates=True
            )
            st.session_state["dashboard_result"] = {
                "ticker": selected_ticker,
                "prices": raw_prices,
                "comparison": comparison,
                "test_predictions": test_predictions,
                "latest_close": latest_close,
                "predicted_return": predicted_return,
                "predicted_close": predicted_close,
                "trend": trend,
                "model_name": bundle["model_name"],
            }
        st.success("Analysis completed successfully!")
    except Exception as exc:
        st.error(f"Could not complete the analysis: {exc}")
        st.info("Check your internet connection and try again. The selected ticker must be supported by Yahoo Finance.")

result = st.session_state.get("dashboard_result")

if result is None:
    st.info("Choose a stock in the sidebar and click **Run analysis and forecast** to start.")
    st.markdown("### What this dashboard does")
    st.markdown(
        "1. Downloads historical daily stock data from Yahoo Finance.\n"
        "2. Builds the project's 24 technical and return-based features.\n"
        "3. Trains Linear Regression, Random Forest and HistGradientBoosting.\n"
        "4. Compares the models with a zero-return naive baseline.\n"
        "5. Refits the selected model on all valid observations for the next-day estimate."
    )
    st.stop()

if result["ticker"] != selected_ticker:
    st.warning(f"The displayed results are for {result['ticker']}. Click **Run analysis and forecast** to analyse {selected_ticker}.")

st.subheader(f"Latest forecast: {result['ticker']}")
metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Latest available close", f"{result['latest_close']:,.2f}")
metric2.metric("Estimated next close", f"{result['predicted_close']:,.2f}", f"{result['predicted_return'] * 100:+.2f}%")
metric3.metric("Predicted next-day return", f"{result['predicted_return'] * 100:+.3f}%")
metric4.metric("Trend signal", result["trend"])
st.caption(f"Selected model: {result['model_name']} | The estimate is not a guaranteed future price.")

left, right = st.columns([2, 1])
with left:
    st.subheader("Historical closing price")
    price_chart = px.line(
        result["prices"].reset_index(), x="Date", y="Close",
        title=f"{result['ticker']} daily closing price", labels={"Close": "Closing price"}
    )
    price_chart.update_layout(height=420, xaxis_title="Date", yaxis_title="Price")
    st.plotly_chart(price_chart, use_container_width=True)
with right:
    st.subheader("Trading volume")
    volume_chart = px.bar(
        result["prices"].tail(120).reset_index(), x="Date", y="Volume",
        title="Daily volume (last 120 sessions)"
    )
    volume_chart.update_layout(height=420, xaxis_title="Date", yaxis_title="Volume")
    st.plotly_chart(volume_chart, use_container_width=True)

st.subheader("Model comparison")
comparison = result["comparison"].copy()
st.dataframe(comparison, use_container_width=True, hide_index=True)
chart_metric = st.selectbox("Compare models using", ["MAE", "RMSE", "R2", "Directional Accuracy (%)"])
bar = px.bar(comparison, x="Model", y=chart_metric, title=f"Model comparison: {chart_metric}")
st.plotly_chart(bar, use_container_width=True)

st.subheader("Test-period actual vs predicted returns")
test = result["test_predictions"].copy()
if not test.empty and {"actual_return", "predicted_return"}.issubset(test.columns):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test.index, y=test["actual_return"] * 100, name="Actual return", mode="lines"))
    fig.add_trace(go.Scatter(x=test.index, y=test["predicted_return"] * 100, name="Predicted return", mode="lines"))
    fig.update_layout(height=420, xaxis_title="Date", yaxis_title="Return (%)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("Test prediction data is not available in the expected format.")

importance_path = Path(config.PLOTS_DIR) / "feature_importance.png"
if importance_path.exists():
    st.subheader("Feature importance")
    st.image(str(importance_path), use_container_width=True)

with st.expander("Show recent historical data"):
    st.dataframe(result["prices"].tail(20), use_container_width=True)

st.caption("Educational project only. Stock returns are noisy; this dashboard is not investment advice.")
