import numpy as np
import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def make_features(prices: pd.DataFrame):
    """Create 24 features available at day t; target is return from t to t+1."""
    close = prices["Close"].astype(float)
    high = prices["High"].astype(float)
    low = prices["Low"].astype(float)
    volume = prices["Volume"].astype(float)
    ret = close.pct_change()
    f = pd.DataFrame(index=prices.index)

    # 1-5: return and lagged return features
    f["return_1d"] = ret
    for lag in (2, 3, 5, 10):
        f[f"return_lag_{lag}d"] = ret.shift(lag)
    # 6-8: RSI and MACD features
    f["rsi_14"] = _rsi(close, 14) / 100.0
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_pct"] = macd / close
    f["macd_signal_pct"] = macd.ewm(span=9, adjust=False).mean() / close
    # 9-12: Bollinger features
    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    f["bb_position"] = (close - ma20) / (2 * sd20)
    f["bb_width"] = (4 * sd20) / ma20
    f["close_vs_sma20"] = close / ma20 - 1
    f["close_vs_sma50"] = close / close.rolling(50).mean() - 1
    # 13-17: volatility and range features
    f["volatility_5d"] = ret.rolling(5).std()
    f["volatility_10d"] = ret.rolling(10).std()
    f["volatility_20d"] = ret.rolling(20).std()
    f["daily_range_pct"] = (high - low) / close
    f["open_close_pct"] = (close - prices["Open"]) / close
    # 18-21: volume features
    f["volume_change"] = volume.pct_change()
    f["volume_vs_sma5"] = volume / volume.rolling(5).mean() - 1
    f["volume_vs_sma20"] = volume / volume.rolling(20).mean() - 1
    f["volume_volatility_20d"] = volume.pct_change().rolling(20).std()
    # 22-24: momentum features
    f["momentum_5d"] = close / close.shift(5) - 1
    f["momentum_10d"] = close / close.shift(10) - 1
    f["momentum_20d"] = close / close.shift(20) - 1

    target = close.shift(-1) / close - 1
    dataset = f.replace([np.inf, -np.inf], np.nan).copy()
    dataset["target_next_return"] = target
    dataset["close_t"] = close
    dataset = dataset.dropna()
    X = dataset.drop(columns=["target_next_return", "close_t"])
    y = dataset["target_next_return"]
    current_close = dataset["close_t"]
    return X, y, current_close
