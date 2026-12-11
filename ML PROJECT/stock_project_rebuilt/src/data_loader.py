from pathlib import Path
import pandas as pd
import yfinance as yf


def load_stock_data(ticker: str, start_date: str, end_date=None) -> pd.DataFrame:
    """Download daily OHLCV data from Yahoo Finance and save a local CSV copy."""
    print(f"Downloading {ticker} data from Yahoo Finance...")
    data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True,
                       progress=False, threads=False)
    if data is None or data.empty:
        raise RuntimeError(
            f"No data returned for {ticker}. Check the ticker, internet connection, "
            "and Yahoo Finance availability."
        )
    # Recent yfinance versions may return MultiIndex columns even for one ticker.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise RuntimeError(f"Yahoo Finance response is missing columns: {missing}")
    data = data[required].copy()
    data.index = pd.to_datetime(data.index)
    data.index.name = "Date"
    data = data.sort_index().dropna(subset=["Close"])
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    data.to_csv(f"data/raw/{ticker.replace('^', '').replace('.', '_')}.csv")
    print(f"Downloaded {len(data)} rows ({data.index.min().date()} to {data.index.max().date()}).")
    return data
