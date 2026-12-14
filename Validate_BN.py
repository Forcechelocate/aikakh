# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
Strategy Validation: V.1, V.2, V.3

V.1  Regime filter: EMA_ADX 15m 180d — compare Sharpe with vol_regime_window=0 vs 20
V.2  Bear period robustness: same confirmed params on Jun–Dec 2025
V.3  Walk-forward OOS: confirmed params on Apr–Jun 2026 (never seen by optimizer)

Run:  python Validate_BN.py
"""
import logging
import os
import sys
from datetime import datetime, timedelta

import numpy as np

import Logger
import Loading_Config
from Back_Testing import BackTesting
from binance import Client

# ------------------------------------------------------------------ #
# Confirmed best params from optimizer (EMA_ADX 15m 180d)            #
# ------------------------------------------------------------------ #
CONFIRMED_PARAMS    = [10, 40, 15, 25]   # ema_short, ema_long, adx_window, adx_threshold
CONFIRMED_SL        = 0.02
CONFIRMED_TP        = 0.05
SYMBOL              = "BTCUSDT"
BAR_LENGTH          = "15m"
TC                  = -0.0005
LEVERAGE            = 2
SLIPPAGE_BPS        = 1.0
FUNDING_RATE        = 0.0001
BASELINE_SHARPE     = 1.85   # holdout Sharpe from original optimizer run


def _separator(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def _run_backtest(client, start, end, vol_regime_window=0, vol_regime_multiplier=2.0,
                  label=""):
    """Instantiate BackTesting, run with confirmed params, return Sharpe."""
    print(f"\n  Fetching {BAR_LENGTH} data: {start} -> {end or 'now'}")
    bt = BackTesting(
        client=client,
        symbol=SYMBOL,
        bar_length=BAR_LENGTH,
        start=start,
        end=end,
        tc=TC,
        leverage=LEVERAGE,
        strategy="EMA_ADX",
        slippage_bps=SLIPPAGE_BPS,
        funding_rate_per8h=FUNDING_RATE,
        vol_regime_window=vol_regime_window,
        vol_regime_multiplier=vol_regime_multiplier,
    )
    n_bars = len(bt.data)
    print(f"  Bars loaded: {n_bars}")
    if n_bars < 200:
        print("  WARNING: fewer than 200 bars — results unreliable.")

    bt.test_strategy(
        CONFIRMED_PARAMS,
        use_sl_tp=True,
        stop_loss_pct=CONFIRMED_SL,
        take_profit_pct=CONFIRMED_TP,
    )
    bt.add_leverage(leverage=LEVERAGE, report=False)

    series = bt.results["strategy"]
    sharpe   = round(bt.calculate_sharpe(series), 4)
    sortino  = round(bt.calculate_sortino(series), 4)
    max_dd   = round(bt.calculate_max_drawdown(series), 4)
    multiple = round(bt.calculate_multiple(series), 4)
    n_trades = int((bt.results["trades"] != 0).sum()) if "trades" in bt.results else "n/a"

    print(f"\n  {'Label':<25}: {label}")
    print(f"  {'Period':<25}: {start} → {end or 'now'}")
    print(f"  {'Bars':<25}: {n_bars}")
    print(f"  {'Sharpe':<25}: {sharpe}")
    print(f"  {'Sortino':<25}: {sortino}")
    print(f"  {'Max Drawdown':<25}: {max_dd:.2%}")
    print(f"  {'Strategy Multiple':<25}: {multiple:.4f}×")
    print(f"  {'Trades (signals)':<25}: {n_trades}")

    return sharpe, sortino, max_dd, multiple


def run_validation():
    Logger.setup_logging(console_level=logging.WARNING)  # suppress debug noise
    logger = logging.getLogger(__name__)

    config_path = os.path.join("Configs", "Config.txt")
    config = Loading_Config.load_config_from_text(config_path)
    api_key, secret_key = Loading_Config.load_api_keys()

    print("\nConnecting to Binance...")
    client = Client(api_key=api_key, api_secret=secret_key, tld="com", testnet=False)
    print("Connected.\n")

    today     = datetime.utcnow()
    start_180 = (today - timedelta(days=180)).strftime("%Y-%m-%d")

    results = {}

    # ------------------------------------------------------------------ #
    # V.1  Regime filter comparison                                        #
    # ------------------------------------------------------------------ #
    _separator("V.1  REGIME FILTER: vol_regime_window=0 vs 20")
    print(f"  Params: {CONFIRMED_PARAMS}  SL={CONFIRMED_SL}  TP={CONFIRMED_TP}")
    print(f"  Baseline holdout Sharpe (no filter): {BASELINE_SHARPE}")

    s0, _, _, _ = _run_backtest(
        client, start_180, None,
        vol_regime_window=0,
        label="No filter (baseline)",
    )
    s20, _, _, _ = _run_backtest(
        client, start_180, None,
        vol_regime_window=20,
        label="vol_regime_window=20",
    )

    results["V1_no_filter"] = s0
    results["V1_with_filter"] = s20

    print(f"\n  VERDICT:")
    print(f"    No filter  Sharpe : {s0}")
    print(f"    Filter=20  Sharpe : {s20}")
    delta = s20 - s0
    print(f"    Delta              : {delta:+.4f}  ({'BETTER' if delta >= 0 else 'WORSE'})")
    print(f"    vs baseline {BASELINE_SHARPE}    : {s20 - BASELINE_SHARPE:+.4f}")

    # ------------------------------------------------------------------ #
    # V.2  Bear period: Jun–Dec 2025                                       #
    # ------------------------------------------------------------------ #
    _separator("V.2  BEAR PERIOD ROBUSTNESS: Jun–Dec 2025")
    print("  Using confirmed params on a period the optimizer never saw.")

    s_bear, srt_bear, dd_bear, mult_bear = _run_backtest(
        client,
        start="2025-06-01",
        end="2025-12-31",
        vol_regime_window=0,
        label="Jun–Dec 2025 (bear period, no filter)",
    )
    s_bear_f, srt_bear_f, dd_bear_f, mult_bear_f = _run_backtest(
        client,
        start="2025-06-01",
        end="2025-12-31",
        vol_regime_window=20,
        label="Jun–Dec 2025 (bear period, filter=20)",
    )

    results["V2_no_filter"] = s_bear
    results["V2_with_filter"] = s_bear_f

    print(f"\n  VERDICT:")
    print(f"    Bear no filter  Sharpe : {s_bear}")
    print(f"    Bear filter=20  Sharpe : {s_bear_f}")
    print(f"    Degradation vs baseline: {s_bear - BASELINE_SHARPE:+.4f}")
    if s_bear < 0:
        print("    ⚠  Negative Sharpe in bear period — strategy reverses in downtrends.")
    elif s_bear < 0.5:
        print("    ⚠  Low Sharpe — strategy underperforms in bear conditions.")
    else:
        print("    ✓  Positive Sharpe in bear period — reasonable robustness.")

    # ------------------------------------------------------------------ #
    # V.3  Walk-forward OOS: Apr–Jun 2026                                  #
    # ------------------------------------------------------------------ #
    _separator("V.3  WALK-FORWARD OOS: Apr–Jun 2026")
    print("  Confirmed params applied to Apr–Jun 2026 (completely unseen data).")
    print("  This period postdates the 180d window used to confirm the params.")

    oos_end = today.strftime("%Y-%m-%d")
    s_oos, srt_oos, dd_oos, mult_oos = _run_backtest(
        client,
        start="2026-04-01",
        end=oos_end,
        vol_regime_window=0,
        label="Apr–Jun 2026 OOS (no filter)",
    )
    s_oos_f, srt_oos_f, dd_oos_f, mult_oos_f = _run_backtest(
        client,
        start="2026-04-01",
        end=oos_end,
        vol_regime_window=20,
        label="Apr–Jun 2026 OOS (filter=20)",
    )

    results["V3_no_filter"] = s_oos
    results["V3_with_filter"] = s_oos_f

    print(f"\n  VERDICT:")
    print(f"    OOS no filter  Sharpe : {s_oos}")
    print(f"    OOS filter=20  Sharpe : {s_oos_f}")
    if s_oos < 0:
        print("    ⚠  Negative OOS Sharpe — strategy may be overfit or regime has changed.")
    elif s_oos < 0.5:
        print("    ⚠  Weak OOS performance — consider retraining.")
    else:
        print("    ✓  Positive OOS Sharpe — strategy generalises to recent unseen data.")

    # ------------------------------------------------------------------ #
    # Final summary                                                        #
    # ------------------------------------------------------------------ #
    _separator("VALIDATION SUMMARY")
    print(f"\n  {'Test':<35} {'Sharpe (no filter)':>20} {'Sharpe (filter=20)':>20}")
    print(f"  {'-'*75}")
    print(f"  {'V.1 180d current (baseline ref)':35} {results['V1_no_filter']:>20.4f} {results['V1_with_filter']:>20.4f}")
    print(f"  {'V.2 Jun–Dec 2025 bear period':35} {results['V2_no_filter']:>20.4f} {results['V2_with_filter']:>20.4f}")
    print(f"  {'V.3 Apr–Jun 2026 OOS':35} {results['V3_no_filter']:>20.4f} {results['V3_with_filter']:>20.4f}")

    print(f"\n  Baseline holdout Sharpe (optimizer, no filter): {BASELINE_SHARPE}")
    print(f"\n  PAPER TRADING RECOMMENDATION:")

    all_positive = all(v > 0 for v in results.values())
    filter_helps = results["V1_with_filter"] >= results["V1_no_filter"]

    if all_positive:
        regime_str = "with vol_regime_window=20" if filter_helps else "with vol_regime_window=0"
        print(f"    ✓  All periods positive → start paper trading {regime_str}")
    else:
        failed = [k for k, v in results.items() if v <= 0]
        print(f"    ⚠  Some periods negative ({failed})")
        print("       Consider retraining before paper trading, or investigate regime.")

    print()


if __name__ == "__main__":
    run_validation()
