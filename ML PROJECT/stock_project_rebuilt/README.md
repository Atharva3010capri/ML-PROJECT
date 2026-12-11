# Stock Price Prediction & Market Trend Analysis

A college-level machine-learning project that predicts the next trading day's **return** from 24 engineered features, converts that return into an estimated next closing price, and compares three regression models against a zero-return naive baseline.

## Requirements
- Windows 10/11
- Python 3.12 recommended (Python 3.10+ may work depending on package wheels)
- Internet connection for Yahoo Finance data download

## Run on Windows
1. Extract this ZIP to a normal folder (for example `C:\Stock_Price_Prediction`).
2. Open the folder.
3. Double-click `run.bat`.

The script creates a fresh `.venv`, installs `requirements.txt`, downloads historical data from Yahoo Finance, trains and evaluates the models, then produces the outputs. **No manual CSV dataset download is required.**

### Manual PowerShell method
Open PowerShell in the extracted project folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

If PowerShell blocks activation, use Command Prompt instead and run `.venv\Scripts\activate.bat`, or run `python -m pip install -r requirements.txt` without activating after calling `.venv\Scripts\python.exe` directly.

## Configuration
Edit `config.py`:
- `TICKER`: `AAPL`, `MSFT`, `TSLA`, `RELIANCE.NS`, etc.
- `START_DATE`: earliest date to download
- `END_DATE`: `None` means latest available date
- `TEST_SIZE`: chronological holdout fraction

Yahoo Finance must provide data for the selected ticker. The program saves a raw CSV copy under `data/raw/`.

## Outputs
- `outputs/model_comparison.csv` — model and baseline metrics
- `outputs/test_predictions.csv` — holdout predictions
- `outputs/plots/predictions.png` — actual vs predicted next closes
- `outputs/plots/returns_scatter.png` — predicted vs actual returns
- `outputs/plots/feature_importance.png` — model feature importance (when supported)
- `outputs/models/best_model.joblib` — model refit on all valid observations

## Methodology and limitations
The target is `Close[t+1] / Close[t] - 1`. Features at time `t` use only data available through time `t`. Data is split chronologically without shuffling. The naive baseline predicts a zero return (tomorrow's close equals today's close). The best model is selected by holdout RMSE, then refit on all valid rows for the next-day forecast.

The market is noisy and non-stationary. Directional accuracy may be near 50%; results are not a guarantee of future performance. This is an educational project, not financial advice. Yahoo Finance data availability and API behavior may change.
