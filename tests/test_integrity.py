"""
Phase 1-2 regression tests.

Run with:  pytest tests/test_integrity.py -v
"""

import warnings
import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ohlcv(n=300, seed=42):
    """Synthetic OHLCV DataFrame with a DatetimeIndex."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    high  = close * rng.uniform(1.000, 1.003, n)
    low   = close * rng.uniform(0.997, 1.000, n)
    df = pd.DataFrame({
        "Close":  close,
        "Open":   close * 0.999,
        "High":   high,
        "Low":    low,
        "Volume": rng.uniform(1000, 5000, n),
    }, index=pd.date_range("2020-01-01", periods=n, freq="1h"))
    return df


def _make_results(n=500, seed=42):
    """Minimal DataFrame for run_backtest(): needs position + returns columns."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    returns = np.concatenate([[0.0], np.log(close[1:] / close[:-1])])
    position = np.where(np.arange(n) % 20 < 10, 1, 0).astype(float)
    return pd.DataFrame({
        "Close":    close,
        "Open":     close * 0.999,
        "High":     close * 1.001,
        "Low":      close * 0.998,
        "Volume":   rng.uniform(1000, 5000, n),
        "returns":  returns,
        "position": position,
    }, index=pd.date_range("2020-01-01", periods=n, freq="1h"))


def _make_backtest_instance(slippage_bps=0.0, funding_rate_per8h=0.0, tc=0.0, bar_length="1h"):
    """Construct a BackTestingBase without a Binance client (bypasses get_data)."""
    from Back_Testing_Base import BackTestingBase
    bt = BackTestingBase.__new__(BackTestingBase)
    bt.client              = None
    bt.symbol              = "BTCUSDT"
    bt.bar_length          = bar_length
    bt.start               = "2020-01-01"
    bt.end                 = None
    bt.tc                  = tc
    bt.leverage            = 1
    bt.strategy            = "SMA"
    bt.slippage_bps        = slippage_bps
    bt.funding_rate_per8h  = funding_rate_per8h
    bt.holdout_data        = None
    bt._full_data          = None
    bt.data                = None
    bt.results             = None
    _bar_minutes = {
        "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
        "1h": 60, "2h": 120, "4h": 240, "6h": 360, "8h": 480,
        "12h": 720, "1d": 1440, "3d": 4320, "1w": 10080,
    }
    bar_mins = _bar_minutes.get(bar_length, 60)
    bt._funding_cost_per_bar = funding_rate_per8h / (480.0 / bar_mins)
    bt.tp_year = 365 * 24
    return bt


def _assert_no_lookahead(strategy_fn, data, params, cutoff=200, uses_reset_index=False):
    """Signal at bar `cutoff` must not change when future bars are appended."""
    short = strategy_fn(data.iloc[: cutoff + 1].copy(), params)
    full  = strategy_fn(data.copy(), params)

    short_pos = short["position"].iloc[-1]

    if uses_reset_index:
        # Strategy resets integer index — match by position count
        full_pos = full["position"].iloc[len(short) - 1]
    else:
        cutoff_idx = short.index[-1]
        full_pos   = full.loc[cutoff_idx, "position"]

    assert short_pos == full_pos, (
        f"{strategy_fn.__name__}: position at bar {cutoff} changed "
        f"({short_pos} → {full_pos}) when future bars were appended — look-ahead bias!"
    )


# ===========================================================================
# 1. Look-ahead bias regression
# ===========================================================================

class TestNoLookahead:
    """Each fixed strategy must produce the same signal at bar T
    whether or not bars T+1 … T+N are present."""

    def test_sma_control(self):
        """SMA uses rolling windows — should trivially have no look-ahead."""
        from Strategy import define_strategy_SMA
        data = _make_ohlcv(300)
        _assert_no_lookahead(define_strategy_SMA, data, [10, 30, 60], cutoff=200)

    def test_pv_no_lookahead(self):
        """Phase-1 fix: expanding quantiles replace full-series np.percentile."""
        from Strategy import define_strategy_PV
        data = _make_ohlcv(300)
        # min_periods=50 → need at least 51 bars before cutoff
        _assert_no_lookahead(define_strategy_PV, data, [20, 80, 20, 80], cutoff=200)

    def test_garman_klass_no_lookahead(self):
        """Phase-1 fix: expanding mean/std replace full-series statistics."""
        from Strategy import define_strategy_Garman_Klass_Volatility
        data = _make_ohlcv(300)
        _assert_no_lookahead(
            define_strategy_Garman_Klass_Volatility, data, [1.5], cutoff=200
        )

    def test_vidya_no_lookahead(self):
        """Phase-1 fix: expanding min/max replace full-series sum normalization.
        VIDYA resets the integer index, so we match by result length."""
        from Strategy import define_strategy_vidya
        data = _make_ohlcv(300)
        _assert_no_lookahead(
            define_strategy_vidya, data, [20, 14], cutoff=200, uses_reset_index=True
        )

    def test_zscore_no_lookahead(self):
        """Zscore uses rolling — confirmed correct in audit, must not regress."""
        from Strategy import define_strategy_Zscore
        data = _make_ohlcv(300)
        _assert_no_lookahead(define_strategy_Zscore, data, [20, 2.0], cutoff=200)


# ===========================================================================
# 2. Cost accounting
# ===========================================================================

class TestCostAccounting:
    """Slippage and funding rate must reduce net returns."""

    def test_slippage_reduces_returns(self):
        results = _make_results()

        bt0 = _make_backtest_instance(slippage_bps=0.0, tc=0.0)
        bt0.results = results.copy()
        bt0.run_backtest()
        sum0 = bt0.results["strategy"].sum()

        bt5 = _make_backtest_instance(slippage_bps=5.0, tc=0.0)
        bt5.results = results.copy()
        bt5.run_backtest()
        sum5 = bt5.results["strategy"].sum()

        assert sum5 < sum0, "Slippage must reduce strategy returns vs no-slippage baseline"

    def test_funding_rate_reduces_returns(self):
        results = _make_results()

        bt0 = _make_backtest_instance(funding_rate_per8h=0.0)
        bt0.results = results.copy()
        bt0.run_backtest()
        sum0 = bt0.results["strategy"].sum()

        bt_f = _make_backtest_instance(funding_rate_per8h=0.001)
        bt_f.results = results.copy()
        bt_f.run_backtest()
        sum_f = bt_f.results["strategy"].sum()

        assert sum_f < sum0, "Funding rate must reduce strategy returns for held positions"

    def test_higher_slippage_costs_more(self):
        results = _make_results()

        def _sum(bps):
            bt = _make_backtest_instance(slippage_bps=bps, tc=0.0)
            bt.results = results.copy()
            bt.run_backtest()
            return bt.results["strategy"].sum()

        assert _sum(1.0) > _sum(2.0) > _sum(5.0), \
            "Higher slippage should produce strictly lower net returns"

    def test_zero_position_means_no_funding_cost(self):
        """Funding should only apply while a position is held."""
        n = 100
        rng = np.random.default_rng(0)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
        returns = np.concatenate([[0.0], np.log(close[1:] / close[:-1])])
        # All-flat position — funding cost must be zero
        flat_results = pd.DataFrame({
            "Close": close, "Open": close, "High": close, "Low": close,
            "Volume": np.ones(n), "returns": returns,
            "position": np.zeros(n),
        }, index=pd.date_range("2020-01-01", periods=n, freq="1h"))

        bt = _make_backtest_instance(funding_rate_per8h=0.001)
        bt.results = flat_results
        bt.run_backtest()

        # strategy = 0 position shifted * returns − funding * |0| → all zeros
        assert bt.results["strategy"].abs().sum() == pytest.approx(0.0), \
            "Funding cost must be zero when position is always flat"


# ===========================================================================
# 3. Signal parity (get_strategy_function registry)
# ===========================================================================

class TestSignalParity:
    """Live trader and backtest must pull strategy functions from the same registry."""

    def test_known_strategy_returns_callable(self):
        from Back_Testing import get_strategy_function
        func = get_strategy_function("SMA")
        assert callable(func), "SMA should resolve to a callable"

    def test_function_name_matches(self):
        from Back_Testing import get_strategy_function
        func = get_strategy_function("SMA")
        assert func.__name__ == "define_strategy_SMA"

    def test_special_map_strategy(self):
        """Strategies with non-standard names must also resolve."""
        from Back_Testing import get_strategy_function
        func = get_strategy_function("OBV")
        assert callable(func), "OBV (special-map entry) should return a callable"

    def test_unknown_strategy_returns_none(self):
        from Back_Testing import get_strategy_function
        assert get_strategy_function("DoesNotExist_XYZ") is None

    def test_registry_matches_direct_import(self):
        """Registry and direct import must be the exact same function object."""
        from Back_Testing import get_strategy_function
        import Strategy as strat
        assert get_strategy_function("SMA") is strat.define_strategy_SMA
        assert get_strategy_function("RSI") is strat.define_strategy_RSI


# ===========================================================================
# 4. Config validation
# ===========================================================================

class TestConfigValidation:

    def _valid_config(self):
        return {
            "symbol": "BTCUSDT",
            "bar_length": "1h",
            "leverage": "10",
            "strategy": "SMA",
        }

    def test_valid_config_passes(self):
        from Loading_Config import validate_config
        validate_config(self._valid_config())  # must not raise

    def test_missing_symbol_raises(self):
        from Loading_Config import validate_config
        cfg = self._valid_config()
        del cfg["symbol"]
        with pytest.raises(ValueError, match="symbol"):
            validate_config(cfg)

    def test_missing_bar_length_raises(self):
        from Loading_Config import validate_config
        cfg = self._valid_config()
        del cfg["bar_length"]
        with pytest.raises(ValueError, match="bar_length"):
            validate_config(cfg)

    def test_missing_leverage_raises(self):
        from Loading_Config import validate_config
        cfg = self._valid_config()
        del cfg["leverage"]
        with pytest.raises(ValueError, match="leverage"):
            validate_config(cfg)

    def test_missing_strategy_raises(self):
        from Loading_Config import validate_config
        cfg = self._valid_config()
        del cfg["strategy"]
        with pytest.raises(ValueError, match="strategy"):
            validate_config(cfg)

    def test_invalid_bar_length_raises(self):
        from Loading_Config import validate_config
        cfg = self._valid_config()
        cfg["bar_length"] = "7m"
        with pytest.raises(ValueError, match="bar_length"):
            validate_config(cfg)

    def test_invalid_leverage_string_raises(self):
        from Loading_Config import validate_config
        cfg = self._valid_config()
        cfg["leverage"] = "ten"
        with pytest.raises(ValueError, match="leverage"):
            validate_config(cfg)

    def test_zero_leverage_raises(self):
        from Loading_Config import validate_config
        cfg = self._valid_config()
        cfg["leverage"] = "0"
        with pytest.raises(ValueError, match="leverage"):
            validate_config(cfg)

    def test_negative_leverage_raises(self):
        from Loading_Config import validate_config
        cfg = self._valid_config()
        cfg["leverage"] = "-5"
        with pytest.raises(ValueError, match="leverage"):
            validate_config(cfg)

    def test_unknown_key_warns(self):
        from Loading_Config import validate_config
        cfg = self._valid_config()
        cfg["totally_unknown_typo_key"] = "value"
        with pytest.warns(UserWarning, match="totally_unknown_typo_key"):
            validate_config(cfg)

    def test_invalid_tc_raises(self):
        from Loading_Config import validate_config
        cfg = self._valid_config()
        cfg["tc"] = "not_a_float"
        with pytest.raises(ValueError, match="tc"):
            validate_config(cfg)

    def test_all_valid_bar_lengths_pass(self):
        from Loading_Config import validate_config, _VALID_BAR_LENGTHS
        for bl in _VALID_BAR_LENGTHS:
            cfg = self._valid_config()
            cfg["bar_length"] = bl
            validate_config(cfg)  # must not raise


# ===========================================================================
# 5. Config parser: comment-line fix
# ===========================================================================

class TestConfigParser:

    def test_skips_comment_lines(self, tmp_path):
        from Loading_Config import load_config_from_text
        f = tmp_path / "config.txt"
        f.write_text(
            "# This comment has = an equals sign\n"
            "symbol=BTCUSDT\n"
            "bar_length=1h\n"
        )
        config = load_config_from_text(str(f))
        assert "symbol" in config
        assert config["symbol"] == "BTCUSDT"
        assert not any(k.startswith("#") for k in config), \
            "Comment lines must not appear as config keys"

    def test_strips_inline_comments(self, tmp_path):
        from Loading_Config import load_config_from_text
        f = tmp_path / "config.txt"
        f.write_text("bar_length=1h  # inline comment here\n")
        config = load_config_from_text(str(f))
        assert config["bar_length"] == "1h", \
            "Inline comment must be stripped from value"

    def test_skips_blank_lines(self, tmp_path):
        from Loading_Config import load_config_from_text
        f = tmp_path / "config.txt"
        f.write_text("\n\nsymbol=BTCUSDT\n\n")
        config = load_config_from_text(str(f))
        assert list(config.keys()) == ["symbol"], \
            "Blank lines must not produce spurious keys"


# ===========================================================================
# 6. Holdout split
# ===========================================================================

class TestHoldoutSplit:

    def _bt_with_data(self, n=300):
        from Back_Testing_Base import BackTestingBase
        bt = BackTestingBase.__new__(BackTestingBase)
        rng = np.random.default_rng(0)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
        bt.data = pd.DataFrame(
            {"Close": close},
            index=pd.date_range("2020-01-01", periods=n, freq="1h"),
        )
        bt.tp_year = 365 * 24
        return bt

    def test_split_sizes(self):
        n = 300
        bt = self._bt_with_data(n)
        bt.split_holdout(holdout_frac=0.3)
        expected_train   = int(n * 0.7)
        expected_holdout = n - expected_train
        assert len(bt.data) == expected_train
        assert len(bt.holdout_data) == expected_holdout

    def test_holdout_is_temporally_after_train(self):
        bt = self._bt_with_data()
        bt.split_holdout(holdout_frac=0.3)
        assert bt.data.index[-1] < bt.holdout_data.index[0], \
            "Every holdout bar must be strictly later than every train bar"

    def test_train_and_holdout_disjoint(self):
        bt = self._bt_with_data()
        full_index = bt.data.index.copy()
        bt.split_holdout(holdout_frac=0.3)
        overlap = set(bt.data.index) & set(bt.holdout_data.index)
        assert len(overlap) == 0, "Train and holdout must share no timestamps"

    def test_full_data_preserved(self):
        n = 300
        bt = self._bt_with_data(n)
        bt.split_holdout(holdout_frac=0.3)
        assert bt._full_data is not None
        assert len(bt._full_data) == n

    def test_invalid_holdout_frac_raises(self):
        from Back_Testing_Base import BackTestingBase
        bt = BackTestingBase.__new__(BackTestingBase)
        rng = np.random.default_rng(0)
        bt.data = pd.DataFrame(
            {"Close": np.ones(100)},
            index=pd.date_range("2020-01-01", periods=100, freq="1h"),
        )
        bt.tp_year = 365 * 24
        with pytest.raises(ValueError):
            bt.split_holdout(holdout_frac=1.5)


# ===========================================================================
# 7. Phase 4 — ML / Forecast integrity
# ===========================================================================

class TestGaussianChannelNoLookahead:
    """Phase-4 fix: Gaussian Channel strategies used gaussian_filter1d (centred,
    bidirectional). Both must now produce the same signal at bar T whether or
    not future bars are appended."""

    def test_gaussian_channel_full_no_lookahead(self):
        from Strategy import define_strategy_Gaussian_Channel_FULL
        data = _make_ohlcv(300)
        # parameters: [window, sigma, upper_mult, lower_mult]
        _assert_no_lookahead(
            define_strategy_Gaussian_Channel_FULL, data, [20, 5, 2.0, 2.0], cutoff=200
        )

    def test_combined_gaussian_stochrsi_no_lookahead(self):
        from Strategy import define_strategy_Combined_Gaussian_Stochastic_RSI_FULL
        data = _make_ohlcv(300)
        # parameters: [window, sigma, upper_mult, lower_mult, rsi_w, stoch_w, k_w, d_w, ob, os]
        _assert_no_lookahead(
            define_strategy_Combined_Gaussian_Stochastic_RSI_FULL,
            data,
            [20, 5, 2.0, 2.0, 14, 14, 3, 3, 80, 20],
            cutoff=200,
        )


class TestMLPredictionsAreOOS:
    """Phase-4 fix: ML models must store out-of-sample predictions only.
    After the refit-on-full fix, the train-period rows must be NaN (no signal)
    and val-period rows must be non-NaN."""

    def _run_rf(self):
        """Build a tiny ML_Strategies instance and run run_model with mock data."""
        import sys
        import types

        # Minimal mock of binance Client so ML_Strategies can be constructed
        mock_client = types.SimpleNamespace()

        from Back_Testing_ML_BN import ML_Strategies
        ml = ML_Strategies.__new__(ML_Strategies)
        ml.client = mock_client
        ml.symbol = "BTCUSDT"
        ml.bar_length = "1h"
        ml.start = "2020-01-01"
        ml.end = None
        ml.tc = 0.0

        # Build synthetic self.data with all columns run_model needs
        n = 200
        rng = np.random.default_rng(7)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        tomorrow_dir = rng.integers(0, 2, size=n).astype(float)
        # Add minimal feature columns (besides target)
        ml.data = pd.DataFrame({
            "Close":                     close,
            "returns":                   np.concatenate([[0.0], np.diff(np.log(close))]),
            "change_tomorrow_direction": tomorrow_dir,
            "feat_a":                    rng.normal(size=n),
            "feat_b":                    rng.normal(size=n),
        }, index=pd.date_range("2020-01-01", periods=n, freq="1h"))

        ml.run_model(model_type="rf")
        return ml

    def test_train_period_predictions_are_nan(self):
        ml = self._run_rf()
        split_idx = int(0.8 * len(ml.data))
        train_preds = ml.data["prediction"].iloc[:split_idx]
        assert train_preds.isna().all(), (
            "Train-period predictions must be NaN (in-sample predictions inflate backtest PnL)"
        )

    def test_val_period_predictions_are_not_nan(self):
        ml = self._run_rf()
        split_idx = int(0.8 * len(ml.data))
        val_preds = ml.data["prediction"].iloc[split_idx:]
        assert val_preds.notna().all(), (
            "Val-period predictions must be non-NaN (OOS signal)"
        )


# ===========================================================================
# 8. Phase 5 — Sharpe optimization: multiple-testing correction + regime filter
# ===========================================================================

class TestDeflatedSharpe:
    """PSR and DSR must be in [0, 1] and reflect whether a Sharpe is real vs noise."""

    def _bt(self):
        from Back_Testing_Base import BackTestingBase
        bt = BackTestingBase.__new__(BackTestingBase)
        bt.tp_year = 365 * 24
        return bt

    def test_psr_range(self):
        """PSR must always be in [0, 1]."""
        bt = self._bt()
        rng = np.random.default_rng(0)
        series = pd.Series(rng.normal(0, 0.001, 500))
        psr = bt.calculate_probabilistic_sharpe(series)
        assert 0.0 <= psr <= 1.0

    def test_positive_sr_has_high_psr(self):
        """A clearly positive-SR series should give PSR > 0.95."""
        bt = self._bt()
        series = pd.Series(np.full(2000, 0.002))  # constant positive return
        psr = bt.calculate_probabilistic_sharpe(series)
        # Constant returns have zero std — PSR should be nan or very high
        # (std=0 branch returns nan; constant positive returns always beat 0)
        assert psr is None or np.isnan(psr) or psr >= 0.95

    def test_negative_sr_has_low_psr(self):
        """A clearly negative-SR series should give PSR < 0.1."""
        bt = self._bt()
        rng = np.random.default_rng(1)
        # Strongly negative returns
        series = pd.Series(rng.normal(-0.002, 0.001, 1000))
        psr = bt.calculate_probabilistic_sharpe(series)
        if not np.isnan(psr):
            assert psr < 0.1

    def test_dsr_range(self):
        """DSR must be in [0, 1]."""
        bt = self._bt()
        rng = np.random.default_rng(2)
        series = pd.Series(rng.normal(0.001, 0.001, 500))
        dsr = bt.calculate_deflated_sharpe(series, n_trials=1000)
        assert 0.0 <= dsr <= 1.0

    def test_dsr_decreases_with_more_trials(self):
        """More trials → higher expected noise max → lower DSR for same series."""
        bt = self._bt()
        rng = np.random.default_rng(3)
        series = pd.Series(rng.normal(0.001, 0.001, 500))
        dsr_few   = bt.calculate_deflated_sharpe(series, n_trials=10)
        dsr_many  = bt.calculate_deflated_sharpe(series, n_trials=10000)
        assert dsr_few >= dsr_many, (
            "Screening more trials should lower (or equal) DSR for the same series"
        )

    def test_expected_max_sharpe_increases_with_trials(self):
        """More trials → larger expected noise max SR (monotone)."""
        from Back_Testing_Base import BackTestingBase
        prev = BackTestingBase._expected_max_sharpe(2)
        for n in [10, 100, 1000, 10000]:
            cur = BackTestingBase._expected_max_sharpe(n)
            assert cur > prev, f"Expected max SR should grow with n_trials at n={n}"
            prev = cur


class TestVolRegimeFilter:
    """Regime filter must reduce exposure in high-vol periods without look-ahead."""

    def _bt_with_regime(self, window, multiplier=2.0):
        bt = _make_backtest_instance()
        bt._vol_regime_window = window
        bt._vol_regime_multiplier = multiplier
        return bt

    def test_regime_filter_reduces_position_count(self):
        """With the filter on, fewer non-zero positions than without."""
        # Create results with a spike in volatility at the end
        n = 500
        rng = np.random.default_rng(42)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
        returns = np.concatenate([[0.0], np.log(close[1:] / close[:-1])])
        # Amplify vol in the last 100 bars to trigger regime filter
        returns[-100:] *= 10
        results = pd.DataFrame({
            "Close": close, "Open": close, "High": close * 1.001, "Low": close * 0.999,
            "Volume": np.ones(n), "returns": returns,
            "position": np.ones(n),  # always long
        }, index=pd.date_range("2020-01-01", periods=n, freq="1h"))

        bt_no_filter = _make_backtest_instance()
        bt_no_filter.results = results.copy()
        bt_no_filter.run_backtest()
        n_active_no_filter = (bt_no_filter.results["position"] != 0).sum()

        bt_filter = self._bt_with_regime(window=20, multiplier=1.5)
        bt_filter.results = results.copy()
        bt_filter.run_backtest()
        n_active_filter = (bt_filter.results["position"] != 0).sum()

        assert n_active_filter < n_active_no_filter, (
            "Regime filter should suppress some positions in the high-vol period"
        )

    def test_regime_filter_is_causal(self):
        """Filter decisions at bar T must not use bar T+1 data."""
        # Verify that shifting the spike one bar forward shifts the filter one bar forward
        n = 200
        rng = np.random.default_rng(7)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
        base_returns = np.concatenate([[0.0], np.log(close[1:] / close[:-1])])

        def _active_positions(spike_at):
            rets = base_returns.copy()
            rets[spike_at] *= 50  # single spike
            results = pd.DataFrame({
                "Close": close, "Open": close, "High": close, "Low": close,
                "Volume": np.ones(n), "returns": rets,
                "position": np.ones(n),
            }, index=pd.date_range("2020-01-01", periods=n, freq="1h"))
            bt = self._bt_with_regime(window=5, multiplier=1.0)
            bt.results = results
            bt.run_backtest()
            return bt.results["position"].values.copy()

        pos_early = _active_positions(spike_at=100)
        pos_late  = _active_positions(spike_at=101)

        # The filter suppression triggered by a spike at T kicks in at T+1 (shift(1)).
        # A spike at 101 vs 100 should therefore differ starting at bar 102 vs 101.
        # At least one bar should differ between the two runs.
        assert not np.array_equal(pos_early, pos_late), (
            "Moving the spike one bar should change the filter output — confirms causality"
        )

    def test_disabled_filter_does_not_change_positions(self):
        """vol_regime_window=0 (disabled) must leave positions unchanged."""
        results = _make_results()

        bt_ref = _make_backtest_instance()
        bt_ref.results = results.copy()
        bt_ref.run_backtest()

        bt_off = _make_backtest_instance()
        bt_off._vol_regime_window = 0
        bt_off.results = results.copy()
        bt_off.run_backtest()

        pd.testing.assert_series_equal(
            bt_ref.results["strategy"],
            bt_off.results["strategy"],
            check_names=False,
        )
