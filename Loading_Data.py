import logging
import os
import hashlib
import time

import numpy as np
import pandas as pd
from binance.client import Client as _BinanceClient

logger = logging.getLogger(__name__)

# Public production client for historical data — no API keys needed,
# much higher rate limits than testnet, same data.
_public_client = _BinanceClient("", "", tld="com", testnet=False)

_CACHE_DIR = os.path.join(os.path.dirname(__file__), ".data_cache")

# Expected bar duration in minutes — used for gap detection in validate_data.
_BAR_MINUTES = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "6h": 360, "8h": 480, "12h": 720,
    "1d": 1440, "3d": 4320, "1w": 10080,
}


def _cache_path(symbol, bar_length, start, end):
    start_key = pd.to_datetime(start).strftime('%Y-%m-%d') if start else 'none'
    end_key   = pd.to_datetime(end).strftime('%Y-%m-%d')   if end   else 'none'
    key = f"{symbol}_{bar_length}_{start_key}_{end_key}"
    h = hashlib.md5(key.encode()).hexdigest()[:8]
    os.makedirs(_CACHE_DIR, exist_ok=True)
    return os.path.join(_CACHE_DIR, f"{symbol}_{bar_length}_{start_key}_{end_key}_{h}.csv")


def validate_data(data, bar_length, min_bars=200):
    """Check downloaded data for common quality issues.

    Returns a list of warning strings (empty = clean).
    Called automatically inside fetch_historical_data.
    """
    issues = []

    if len(data) < min_bars:
        issues.append(f"only {len(data)} bars — need at least {min_bars}")

    expected_minutes = _BAR_MINUTES.get(bar_length)
    if expected_minutes and isinstance(data.index, pd.DatetimeIndex):
        expected_delta = pd.Timedelta(minutes=expected_minutes)
        diffs = data.index.to_series().diff().dropna()
        gaps = diffs[diffs > expected_delta * 3]
        if not gaps.empty:
            sample = [str(t) for t in gaps.index[:3].tolist()]
            issues.append(
                f"{len(gaps)} gap(s) >{expected_minutes * 3}min detected; "
                f"first at: {sample}"
            )

    if "High" in data.columns and "Low" in data.columns:
        bar_range = data["High"] - data["Low"]
        median_range = bar_range.median()
        if median_range > 0:
            outliers = bar_range[bar_range > median_range * 5]
            if not outliers.empty:
                issues.append(
                    f"{len(outliers)} outlier bar(s) with range > 5× median "
                    f"({median_range:.4f})"
                )

    return issues


def _load_from_cache(cache_file, bar_length):
    """Read a cached OHLCV CSV back into the standard DataFrame schema, or
    return None if no cache file exists yet."""
    if not os.path.exists(cache_file):
        return None
    logger.info(f"Loading cached data from {cache_file}")
    data = pd.read_csv(cache_file, index_col="Date", parse_dates=True)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["returns"] = np.log(data["Close"] / data["Close"].shift(1))
    data["Complete"] = [True] * (len(data) - 1) + [False]
    logger.info(f"Loaded {len(data)} candles from cache.")
    _report_validation(data, bar_length)
    return data


def fetch_historical_data(client, symbol, bar_length, start, end=None):
    cache_file = _cache_path(symbol, bar_length, start, end)

    cached = _load_from_cache(cache_file, bar_length)
    if cached is not None:
        return cached

    start_str = start
    end_str = end
    all_bars = []
    current_start_str = start_str
    previous_candles_count = 0

    while True:
        logger.info(
            f"Requesting data from "
            f"{pd.to_datetime(current_start_str).strftime('%Y-%m-%d %H:%M')}..."
        )
        bars = _public_client.futures_historical_klines(
            symbol=symbol,
            interval=bar_length,
            start_str=current_start_str,
            end_str=end_str,
            limit=1000,
        )

        if not bars:
            logger.info("No more data available from API.")
            break

        all_bars.extend(bars)
        last_timestamp = pd.to_datetime(bars[-1][0], unit="ms")
        current_start_str = (
            last_timestamp + pd.Timedelta(milliseconds=1)
        ).strftime('%Y-%m-%d %H:%M')
        logger.info(f"Collected {len(all_bars)} candles so far...")

        if len(all_bars) == previous_candles_count + 1:
            logger.debug("Only one new candle returned — download complete.")
            break
        previous_candles_count = len(all_bars)
        time.sleep(0.5)

    logger.info(f"Total of {len(all_bars)} candles collected.")

    data = pd.DataFrame(all_bars)
    data["Date"] = pd.to_datetime(data.iloc[:, 0], unit="ms")
    data.columns = [
        "Open Time", "Open", "High", "Low", "Close", "Volume",
        "Close Time", "Quote Asset Volume", "Number of Trades",
        "Taker Buy Base Asset Volume", "Taker Buy Quote Asset Volume", "Ignore", "Date",
    ]
    data = data[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
    data.set_index("Date", inplace=True)
    for column in data.columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["returns"] = np.log(data["Close"] / data["Close"].shift(1))
    data["Complete"] = [True] * (len(data) - 1) + [False]

    data.to_csv(cache_file)
    logger.info(f"Data cached to {cache_file}")

    _report_validation(data, bar_length)
    return data


def _report_validation(data, bar_length):
    issues = validate_data(data, bar_length)
    if issues:
        for issue in issues:
            logger.warning(f"Data validation: {issue}")
    else:
        logger.debug("Data validation: OK")


def _cache_path_multi(broker, market_type, symbol, bar_length, start, end):
    """Same scheme as _cache_path, namespaced by broker so OKX/Bybit/etc.
    data never collides with Binance's cache (or each other)."""
    start_key = pd.to_datetime(start).strftime('%Y-%m-%d') if start else 'none'
    end_key   = pd.to_datetime(end).strftime('%Y-%m-%d')   if end   else 'none'
    key = f"{broker}_{market_type}_{symbol}_{bar_length}_{start_key}_{end_key}"
    h = hashlib.md5(key.encode()).hexdigest()[:8]
    os.makedirs(_CACHE_DIR, exist_ok=True)
    return os.path.join(_CACHE_DIR, f"{broker}_{symbol}_{bar_length}_{start_key}_{end_key}_{h}.csv")


def fetch_historical_data_multi_broker(broker, market_type, symbol, bar_length, start, end=None):
    """Historical OHLCV fetch for the ccxt-backed brokers (OKX, Bybit, MEXC,
    KuCoin, Kraken, Coinbase). Binance keeps using fetch_historical_data()
    above, unchanged. Same on-disk cache and validation pipeline as Binance —
    only the raw-fetch step differs, via Broker_CCXT.CcxtBrokerClient.
    """
    from Broker_CCXT import CcxtBrokerClient  # local import: keeps ccxt optional for Binance-only runs

    cache_file = _cache_path_multi(broker, market_type, symbol, bar_length, start, end)

    cached = _load_from_cache(cache_file, bar_length)
    if cached is not None:
        return cached

    logger.info(f"Requesting {broker} ({market_type}) {symbol} {bar_length} history from {start}...")
    ccxt_client = CcxtBrokerClient(broker=broker, market_type=market_type)
    data = ccxt_client.fetch_historical_ohlcv(symbol, bar_length, start, end)
    logger.info(f"Total of {len(data)} candles collected.")

    data.to_csv(cache_file)
    logger.info(f"Data cached to {cache_file}")

    _report_validation(data, bar_length)
    return data
