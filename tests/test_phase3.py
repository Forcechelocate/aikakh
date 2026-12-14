# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Phase 3 unit tests: data validation, state persistence, risk sizing.

Run with:  pytest tests/test_phase3.py -v
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_clean_ohlcv(n=300, bar_length="1h"):
    """Clean OHLCV with regular 1h spacing and no outliers."""
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    bar_range = close * 0.002  # consistent ~0.2% range
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close + bar_range,
            "Low": close - bar_range,
            "Close": close,
            "Volume": rng.uniform(1000, 5000, n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="1h"),
    )


def _make_trader_stub(symbol="BTCUSDT", strategy="EMA_ADX", position=1,
                      units=0.01, cum_profits=50.0, n_trades=5,
                      stop_loss_price=28000.0, stop_order_id="ORD001"):
    """Minimal FuturesTrader instance bypassing __init__."""
    from Trader import FuturesTrader
    trader = FuturesTrader.__new__(FuturesTrader)
    trader.symbol          = symbol
    trader.strategy        = strategy
    trader.bar_length      = "1h"
    trader.position        = position
    trader.units           = units
    trader.filled_units    = units
    trader.cum_profits     = cum_profits
    trader.N_trades        = n_trades
    trader.stop_loss_price = stop_loss_price
    trader.stop_order_id   = stop_order_id
    return trader


# ===========================================================================
# 1. validate_data()
# ===========================================================================

class TestValidateData:

    def test_clean_data_returns_no_issues(self):
        from Loading_Data import validate_data
        data = _make_clean_ohlcv(300)
        issues = validate_data(data, "1h", min_bars=200)
        assert issues == [], f"Expected no issues, got: {issues}"

    def test_too_few_bars_triggers_issue(self):
        from Loading_Data import validate_data
        data = _make_clean_ohlcv(100)
        issues = validate_data(data, "1h", min_bars=200)
        assert any("bars" in i for i in issues), \
            f"Expected a min-bars warning, got: {issues}"

    def test_min_bars_threshold_is_respected(self):
        from Loading_Data import validate_data
        data = _make_clean_ohlcv(50)
        issues_strict = validate_data(data, "1h", min_bars=100)
        issues_loose  = validate_data(data, "1h", min_bars=50)
        assert any("bars" in i for i in issues_strict)
        assert not any("bars" in i for i in issues_loose)

    def test_gap_in_index_triggers_warning(self):
        from Loading_Data import validate_data
        data = _make_clean_ohlcv(300)
        # Insert a 10-hour jump between bars 150 and 151
        new_index = data.index.tolist()
        new_index[151] = new_index[150] + pd.Timedelta(hours=10)
        for i in range(152, len(new_index)):
            new_index[i] = new_index[151] + pd.Timedelta(hours=(i - 151))
        data.index = pd.DatetimeIndex(new_index)
        issues = validate_data(data, "1h", min_bars=200)
        assert any("gap" in i.lower() for i in issues), \
            f"Expected a gap warning, got: {issues}"

    def test_no_false_gap_on_regular_data(self):
        from Loading_Data import validate_data
        data = _make_clean_ohlcv(300)
        issues = validate_data(data, "1h", min_bars=200)
        assert not any("gap" in i.lower() for i in issues)

    def test_outlier_bar_triggers_warning(self):
        from Loading_Data import validate_data
        data = _make_clean_ohlcv(300)
        # Make bar 100 a massive spike (50× normal range)
        median_range = (data["High"] - data["Low"]).median()
        data.at[data.index[100], "High"] = data.at[data.index[100], "Close"] + median_range * 60
        issues = validate_data(data, "1h", min_bars=200)
        assert any("outlier" in i.lower() for i in issues), \
            f"Expected an outlier warning, got: {issues}"

    def test_no_false_outlier_on_clean_data(self):
        from Loading_Data import validate_data
        data = _make_clean_ohlcv(300)
        issues = validate_data(data, "1h", min_bars=200)
        assert not any("outlier" in i.lower() for i in issues)

    def test_unknown_bar_length_skips_gap_check(self):
        """Unknown bar_length (e.g. '7m') must not raise — just skip gap detection."""
        from Loading_Data import validate_data
        data = _make_clean_ohlcv(300)
        issues = validate_data(data, "7m", min_bars=200)
        # Should return clean (no crash), possible min_bars issue only
        assert not any("gap" in i.lower() for i in issues)

    def test_returns_list(self):
        from Loading_Data import validate_data
        data = _make_clean_ohlcv(300)
        result = validate_data(data, "1h")
        assert isinstance(result, list)


# ===========================================================================
# 2. State file round-trip
# ===========================================================================

class TestStateFileRoundTrip:
    """_save_state writes a JSON file; _load_state must restore all fields."""

    def test_round_trip_restores_position(self, tmp_path, monkeypatch):
        import Trader
        monkeypatch.setattr(Trader, "_STATE_FILE", str(tmp_path / "state.json"))

        writer = _make_trader_stub(position=1, cum_profits=123.45, n_trades=7)
        writer._save_state()

        reader = _make_trader_stub(position=0, cum_profits=0.0, n_trades=0)
        loaded = reader._load_state()

        assert loaded is True
        assert reader.position    == 1
        assert reader.cum_profits == pytest.approx(123.45)
        assert reader.N_trades    == 7

    def test_round_trip_restores_stop_loss(self, tmp_path, monkeypatch):
        import Trader
        monkeypatch.setattr(Trader, "_STATE_FILE", str(tmp_path / "state.json"))

        writer = _make_trader_stub(stop_loss_price=29500.0, stop_order_id="XYZ789")
        writer._save_state()

        reader = _make_trader_stub(stop_loss_price=None, stop_order_id=None)
        reader._load_state()

        assert reader.stop_loss_price == pytest.approx(29500.0)
        assert reader.stop_order_id   == "XYZ789"

    def test_missing_file_returns_false(self, tmp_path, monkeypatch):
        import Trader
        monkeypatch.setattr(Trader, "_STATE_FILE", str(tmp_path / "nonexistent.json"))

        trader = _make_trader_stub()
        result = trader._load_state()
        assert result is False

    def test_symbol_mismatch_ignored(self, tmp_path, monkeypatch):
        """State saved for ETHUSDT must not restore into a BTCUSDT instance."""
        import Trader
        monkeypatch.setattr(Trader, "_STATE_FILE", str(tmp_path / "state.json"))

        writer = _make_trader_stub(symbol="ETHUSDT", position=1)
        writer._save_state()

        reader = _make_trader_stub(symbol="BTCUSDT", position=0)
        loaded = reader._load_state()

        assert loaded is False
        assert reader.position == 0  # must not be overwritten

    def test_strategy_mismatch_ignored(self, tmp_path, monkeypatch):
        import Trader
        monkeypatch.setattr(Trader, "_STATE_FILE", str(tmp_path / "state.json"))

        writer = _make_trader_stub(strategy="SMA", position=-1)
        writer._save_state()

        reader = _make_trader_stub(strategy="EMA_ADX", position=0)
        loaded = reader._load_state()

        assert loaded is False
        assert reader.position == 0

    def test_clear_state_removes_file(self, tmp_path, monkeypatch):
        import Trader
        state_path = str(tmp_path / "state.json")
        monkeypatch.setattr(Trader, "_STATE_FILE", state_path)

        writer = _make_trader_stub()
        writer._save_state()
        assert os.path.exists(state_path)

        writer._clear_state()
        assert not os.path.exists(state_path)

    def test_clear_state_on_missing_file_does_not_raise(self, tmp_path, monkeypatch):
        import Trader
        monkeypatch.setattr(Trader, "_STATE_FILE", str(tmp_path / "state.json"))
        trader = _make_trader_stub()
        trader._clear_state()  # must not raise even if file doesn't exist

    def test_state_file_is_valid_json(self, tmp_path, monkeypatch):
        import Trader
        state_path = str(tmp_path / "state.json")
        monkeypatch.setattr(Trader, "_STATE_FILE", state_path)

        writer = _make_trader_stub()
        writer._save_state()

        with open(state_path) as f:
            data = json.load(f)

        assert "symbol"   in data
        assert "strategy" in data
        assert "position" in data
        assert "timestamp" in data

    def test_corrupt_json_returns_false(self, tmp_path, monkeypatch):
        import Trader
        state_path = str(tmp_path / "state.json")
        monkeypatch.setattr(Trader, "_STATE_FILE", state_path)

        with open(state_path, "w") as f:
            f.write("{ this is not valid JSON !!!}")

        trader = _make_trader_stub()
        result = trader._load_state()
        assert result is False


# ===========================================================================
# 3. Risk sizing formula
# ===========================================================================

class TestRiskSizing:
    """Risk-based sizing: units = (balance × risk) / (price × sl_pct)."""

    def test_basic_sizing(self):
        # units = (1000 × 0.01) / (50000 × 0.02) = 10 / 1000 = 0.01
        balance      = 1000.0
        risk_per_trade = 0.01  # 1%
        price        = 50_000.0
        stop_loss_pct = 0.02   # 2%
        units = (balance * risk_per_trade) / (price * stop_loss_pct)
        assert units == pytest.approx(0.01)

    def test_larger_balance_more_units(self):
        price = 50_000.0; sl = 0.02
        u1 = (1_000.0 * 0.01) / (price * sl)
        u2 = (10_000.0 * 0.01) / (price * sl)
        assert u2 > u1

    def test_tighter_stop_loss_more_units(self):
        """Tighter SL → more units for the same monetary risk."""
        balance = 1000.0; price = 50_000.0; risk = 0.01
        u_tight = (balance * risk) / (price * 0.01)
        u_wide  = (balance * risk) / (price * 0.05)
        assert u_tight > u_wide

    def test_higher_risk_more_units(self):
        balance = 1000.0; price = 50_000.0; sl = 0.02
        u_low  = (balance * 0.005) / (price * sl)
        u_high = (balance * 0.02)  / (price * sl)
        assert u_high > u_low

    def test_zero_risk_per_trade_uses_fixed_fallback(self):
        """risk_per_trade=0 should fall through to fixed trade_value path."""
        risk_per_trade = 0.0
        trade_value = 500.0
        current_price = 50_000.0
        if risk_per_trade > 0:
            units = (1000.0 * risk_per_trade) / (current_price * 0.02)
        else:
            units = trade_value / current_price
        assert units == pytest.approx(0.01)
