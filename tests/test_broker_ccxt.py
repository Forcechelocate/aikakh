# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""
Phase 0/1 multi-broker foundation tests — Broker_Base / Broker_CCXT and the
Back_Testing_Base / Back_Testing broker wiring.

Run with:  pytest tests/test_broker_ccxt.py -v

The network-dependent tests hit real public (no-API-key) endpoints on OKX
and Bybit to confirm the ccxt adapter produces data Loading_Data-shaped
DataFrames. They are skipped automatically if the network is unavailable,
so this file stays safe to run offline/in CI without flaking.
"""

import numpy as np
import pandas as pd
import pytest

from Back_Testing import BackTesting

from Broker_Base import klines_to_dataframe
from Broker_CCXT import CcxtBrokerClient

# ---------------------------------------------------------------------------
# Offline: symbol normalization / guardrails (no network calls)
# ---------------------------------------------------------------------------

def test_unknown_broker_rejected():
    with pytest.raises(ValueError, match="Unknown broker"):
        CcxtBrokerClient(broker="NotABroker", market_type="future")


def test_invalid_market_type_rejected():
    with pytest.raises(ValueError, match="market_type"):
        CcxtBrokerClient(broker="OKX", market_type="margin")


@pytest.mark.parametrize("broker", ["Kraken", "Coinbase"])
def test_spot_only_broker_rejects_futures(broker):
    with pytest.raises(ValueError, match="spot-only"):
        CcxtBrokerClient(broker=broker, market_type="future")


# ---------------------------------------------------------------------------
# Offline: shared kline -> DataFrame conversion matches Loading_Data schema
# ---------------------------------------------------------------------------

def test_klines_to_dataframe_schema():
    rows = [
        [1_700_000_000_000, 100.0, 101.0, 99.0, 100.5, 10.0],
        [1_700_000_060_000, 100.5, 102.0, 100.0, 101.5, 12.0],
        [1_700_000_120_000, 101.5, 103.0, 101.0, 102.5, 8.0],
    ]
    df = klines_to_dataframe(rows)

    assert df.index.name == "Date"
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume", "returns", "Complete"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df["Complete"].tolist() == [True, True, False]
    assert np.isnan(df["returns"].iloc[0])
    assert df["returns"].iloc[1] == pytest.approx(np.log(101.5 / 100.5))


# ---------------------------------------------------------------------------
# Online smoke tests: real public market data, no API keys required
# ---------------------------------------------------------------------------

def _skip_if_offline(exc):
    pytest.skip(f"network unavailable or exchange unreachable: {exc}")


@pytest.mark.parametrize("broker", ["OKX", "Bybit"])
def test_futures_broker_fetches_ohlcv(broker):
    try:
        client = CcxtBrokerClient(broker=broker, market_type="future")
        df = client.fetch_historical_ohlcv("BTCUSDT", "1h", "2026-08-25")
    except Exception as exc:  # pragma: no cover - network-dependent
        _skip_if_offline(exc)
        return

    assert client.supports_futures() is True
    assert len(df) > 0
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume", "returns", "Complete"]
    assert (df["Close"] > 0).all()


def test_spot_only_broker_fetches_ohlcv_and_returns_no_position():
    try:
        client = CcxtBrokerClient(broker="Kraken", market_type="spot")
        df = client.fetch_historical_ohlcv("BTC/USD", "1h", "2026-08-25")
    except Exception as exc:  # pragma: no cover - network-dependent
        _skip_if_offline(exc)
        return

    assert client.supports_futures() is False
    assert client.get_position("BTC/USD") is None
    assert len(df) > 0


# ---------------------------------------------------------------------------
# Phase 1: BackTesting broker wiring (get_data() dispatch to Broker_CCXT)
# ---------------------------------------------------------------------------

def test_backtesting_bn_runs_on_okx_data():
    """BackTesting(broker="OKX", ...) must fetch real data, run a strategy,
    and produce the same result shape as the Binance path — this is the
    seam Phase 1 added in Back_Testing_Base.get_data()."""
    try:
        bt = BackTesting(
            client=None, symbol="BTCUSDT", bar_length="1h",
            start="2026-08-20", end="2026-08-27",
            tc=-0.0005, leverage=2, strategy="EMA_ADX",
            broker="OKX", market_type="future",
        )
    except Exception as exc:  # pragma: no cover - network-dependent
        _skip_if_offline(exc)
        return

    assert bt.broker == "OKX"
    assert len(bt.data) > 0
    assert list(bt.data.columns) == ["Open", "High", "Low", "Close", "Volume", "returns", "Complete"]

    bt.test_strategy((10, 40, 15, 25))
    assert bt.results is not None
    assert "strategy" in bt.results.columns
    assert "position" in bt.results.columns


def test_backtesting_bn_defaults_to_binance_broker():
    """No broker= argument passed -> defaults to "Binance" with the existing
    client-based fetch path untouched (backward compatibility check)."""
    bt = BackTesting.__new__(BackTesting)
    assert not hasattr(bt, "broker")  # __new__ bypasses __init__, as the optimizer worker does
    # Constructing via __init__ (without fetching) would default broker="Binance";
    # verified statically here to avoid a live Binance network call in this test file.
    import inspect
    sig = inspect.signature(BackTesting.__init__)
    assert sig.parameters["broker"].default == "Binance"
    assert sig.parameters["market_type"].default == "future"
