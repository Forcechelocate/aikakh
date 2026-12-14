"""
Strategy Selector — tournament mode.

For each candidate strategy:
  1. Runs robust parallel optimization (cross-validation, same config as normal backtest)
  2. Re-evaluates the best found params on the held-out data that was never seen
  3. Ranks all candidates by holdout Sharpe
  4. Prints a leaderboard and writes Optimize/strategy_selection.json

Usage — set in Config.txt:
    Perform_StrategySelection = True
    selection_strategies      = SuperTrend,Keltner_Stochastic_RSI,...
    (leave selection_strategies empty to use built-in defaults for the configured bar_length)
"""

import json
import logging
import os
from datetime import datetime, timedelta

import matplotlib.pyplot as plt

import numpy as np
from tabulate import tabulate

from Back_Testing import BackTesting
from Loading_Strategy import StrategyLoader

logger = logging.getLogger(__name__)
os.makedirs("Optimize", exist_ok=True)

# ── Curated defaults per timeframe ────────────────────────────────────────────
_DEFAULTS_BY_TF = {
    "1m": [
        "SuperTrend", "PSAR_momentum", "Keltner_Stochastic_RSI", "EMA_cross",
        "Stochastic_RSI_FULL", "RSI", "Bollinger_Keltner_Squeeze", "AMA",
        "HMA_Stochastic_RSI", "Supertrend_Stochastic_RSI",
    ],
    "3m": [
        "SuperTrend", "Keltner_Stochastic_RSI", "PSAR_momentum",
        "Bollinger_Keltner_Squeeze", "EMA_ADX", "AMA",
        "HMA_Stochastic_RSI", "Supertrend_Stochastic_RSI", "MACD_RSI", "RSI_Bollinger",
    ],
    "5m": [
        "EMA_ADX", "MACD_RSI", "SuperTrend", "Keltner_Stochastic_RSI",
        "Bollinger_Keltner_Squeeze", "RSI_Bollinger", "ADX_DI",
        "Stochastic_RSI_FULL", "HMA_Stochastic_RSI", "Supertrend_Stochastic_RSI",
    ],
    "15m": [
        "MACD_RSI", "EMA_ADX", "RSI_Bollinger", "SuperTrend", "ADX_DI",
        "Bollinger_Keltner_Squeeze", "Ichimoku", "Chandelier_Exit",
        "Stochastic_RSI_FULL", "Trend_Momentum_RSI_Volatility",
    ],
}
_DEFAULT_FALLBACK = [
    "SuperTrend", "EMA_ADX", "MACD_RSI", "Keltner_Stochastic_RSI",
    "RSI_Bollinger", "Bollinger_Keltner_Squeeze", "AMA",
    "HMA_Stochastic_RSI", "Supertrend_Stochastic_RSI", "ADX_DI",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _compute_holdout_sharpe(bt, best_params, full_param_names, leverage):
    """Run best_params on bt.holdout_data and return the annualised Sharpe."""
    holdout_data = getattr(bt, "holdout_data", None)
    if holdout_data is None or holdout_data.empty:
        return float("nan")

    orig_data    = bt.data
    orig_tp      = bt.tp_year
    orig_results = bt.results

    try:
        bt.data = holdout_data
        days = (holdout_data.index[-1] - holdout_data.index[0]).days / 365.25
        bt.tp_year = holdout_data["Close"].count() / max(days, 1e-6)
        bt.results = None

        param_dict = dict(zip(full_param_names, best_params))
        sl = param_dict.pop("stop_loss_pct", None)
        tp = param_dict.pop("take_profit_pct", None)
        strat_params = tuple(param_dict.values())

        bt.test_strategy(
            strat_params,
            use_sl_tp=(sl is not None and tp is not None),
            stop_loss_pct=sl or 0.03,
            take_profit_pct=tp or 0.06,
        )
        bt.add_leverage(leverage, report=False)
        log_ret = np.log(bt.results["strategy_leverage"].add(1))
        return float(bt.calculate_sharpe(log_ret))

    except Exception as e:
        logger.error(f"Holdout Sharpe calculation failed: {e}")
        return float("nan")
    finally:
        bt.data    = orig_data
        bt.tp_year = orig_tp
        bt.results = orig_results


# ── Public entry point ────────────────────────────────────────────────────────

def run_selector(
    client,
    start_date,
    end_date,
    symbol,
    bar_length,
    tc,
    leverage,
    candidate_strategies=None,
    opt_metric="Robust",
    opt_n_splits=5,
    opt_min_trades=30,
    opt_min_win_rate=0.40,
    opt_max_drawdown=-0.50,
    opt_warmup_bars=150,
    opt_max_workers=None,
    opt_min_valid_folds=1,
    opt_win_rate_floor=0.20,
    opt_min_data_bars=200,
    opt_sl_range=None,
    opt_tp_range=None,
    win_rate_penalty_mult=2.0,
    drawdown_penalty_mult=1.0,
    sharpe_penalty_mult=0.5,
    holdout_frac=0.30,
    slippage_bps=1.0,
    funding_rate_per8h=0.0001,
    vol_regime_window=0,
    vol_regime_multiplier=2.0,
    broker="Binance",
    market_type="future",
    output_path=None,
):
    strategy_loader = StrategyLoader(os.path.join("Configs", "strategies_config.json"))

    candidates = candidate_strategies or _DEFAULTS_BY_TF.get(bar_length, _DEFAULT_FALLBACK)

    print(f"\n{'='*62}")
    print(f"  STRATEGY SELECTOR")
    print(f"  {len(candidates)} candidates | {symbol} {bar_length}")
    print(f"  Optimization metric : {opt_metric}")
    print(f"  Holdout fraction    : {holdout_frac:.0%}")
    print(f"{'='*62}\n")

    leaderboard = []

    for idx, strategy_name in enumerate(candidates, 1):
        if strategy_name not in strategy_loader.strategies:
            logger.warning(f"[{idx}/{len(candidates)}] '{strategy_name}' not in strategies_config.json — skipping.")
            continue

        plt.close("all")   # clear any figures from the previous strategy
        print(f"[{idx}/{len(candidates)}] {strategy_name} — optimizing ...", flush=True)
        logger.info(f"Strategy Selector [{idx}/{len(candidates)}]: {strategy_name}")

        try:
            _, _default_params, param_ranges = strategy_loader.process_strategy(strategy_name, False)

            bt = BackTesting(
                client=client, symbol=symbol, bar_length=bar_length,
                start=start_date, end=end_date, tc=tc, leverage=leverage,
                strategy=strategy_name,
                slippage_bps=slippage_bps,
                funding_rate_per8h=funding_rate_per8h,
                vol_regime_window=vol_regime_window,
                vol_regime_multiplier=vol_regime_multiplier,
                broker=broker,
                market_type=market_type,
            )

            full_ranges = dict(param_ranges)
            if opt_sl_range:
                full_ranges["stop_loss_pct"] = opt_sl_range
            if opt_tp_range:
                full_ranges["take_profit_pct"] = opt_tp_range

            best_params = bt.optimize_strategy_parallel(
                param_ranges=full_ranges,
                metric=opt_metric,
                output_file=f"selector_{strategy_name}.csv",
                max_workers=opt_max_workers,
                n_splits=opt_n_splits,
                min_trades=opt_min_trades,
                min_win_rate=opt_min_win_rate,
                max_drawdown_limit=opt_max_drawdown,
                warmup_bars=opt_warmup_bars,
                holdout_frac=holdout_frac,
                min_valid_folds=opt_min_valid_folds,
                win_rate_floor=opt_win_rate_floor,
                min_data_bars=opt_min_data_bars,
                win_rate_penalty_mult=win_rate_penalty_mult,
                drawdown_penalty_mult=drawdown_penalty_mult,
                sharpe_penalty_mult=sharpe_penalty_mult,
            )

            if best_params is None:
                logger.warning(f"{strategy_name}: optimization returned no valid params.")
                leaderboard.append({
                    "strategy": strategy_name, "holdout_sharpe": float("nan"),
                    "best_params": None, "param_names": [], "status": "no valid params",
                })
                continue

            h_sharpe = _compute_holdout_sharpe(bt, best_params, list(full_ranges.keys()), leverage)

            sharpe_str = f"{h_sharpe:.3f}" if not np.isnan(h_sharpe) else "N/A"
            print(f"    → holdout Sharpe: {sharpe_str}")
            logger.info(f"{strategy_name} holdout Sharpe: {sharpe_str}")

            leaderboard.append({
                "strategy": strategy_name,
                "holdout_sharpe": h_sharpe,
                "best_params": best_params,
                "param_names": list(full_ranges.keys()),
                "status": "ok",
            })

        except Exception as e:
            logger.error(f"[{idx}/{len(candidates)}] {strategy_name} failed: {e}", exc_info=True)
            leaderboard.append({
                "strategy": strategy_name, "holdout_sharpe": float("nan"),
                "best_params": None, "param_names": [], "status": "error",
            })

    # ── Sort ──────────────────────────────────────────────────────────────────
    leaderboard.sort(
        key=lambda x: x["holdout_sharpe"] if not np.isnan(x["holdout_sharpe"]) else -999,
        reverse=True,
    )
    for i, entry in enumerate(leaderboard, 1):
        entry["rank"] = i

    # ── Leaderboard table ─────────────────────────────────────────────────────
    table_rows = []
    for e in leaderboard:
        sharpe_str = f"{e['holdout_sharpe']:.3f}" if not np.isnan(e["holdout_sharpe"]) else "N/A"
        table_rows.append([e["rank"], e["strategy"], sharpe_str, e["status"]])

    print(f"\n{'='*62}")
    print("  LEADERBOARD — ranked by holdout Sharpe (data optimizer never saw)")
    print(f"{'='*62}")
    print(tabulate(table_rows, headers=["Rank", "Strategy", "Holdout Sharpe", "Status"], tablefmt="grid"))

    # ── Recommendation ────────────────────────────────────────────────────────
    valid = [e for e in leaderboard if e["status"] == "ok" and not np.isnan(e["holdout_sharpe"])]
    if valid:
        winner = valid[0]
        strategy_params_only = {
            k: v for k, v in zip(winner["param_names"], winner["best_params"])
            if k not in ("stop_loss_pct", "take_profit_pct")
        }
        params_str = ", ".join(f"{k}={v}" for k, v in strategy_params_only.items())

        print(f"\n{'='*62}")
        print(f"  RECOMMENDATION")
        print(f"  Strategy       : {winner['strategy']}")
        print(f"  Holdout Sharpe : {winner['holdout_sharpe']:.3f}")
        print(f"  Best params    : {params_str}")
        print(f"{'='*62}")
        print(f"\n  To use the winner, set in Config.txt:")
        print(f"      strategy={winner['strategy']}")
        print(f"  Then run with Perform_BackTesting=True to verify on full data.\n")

        output = {
            "recommended_strategy": winner["strategy"],
            "bar_length": bar_length,
            "symbol": symbol,
            "holdout_sharpe": round(winner["holdout_sharpe"], 4),
            "best_params": dict(zip(winner["param_names"], winner["best_params"])),
            "leaderboard": [
                {
                    "rank": e["rank"],
                    "strategy": e["strategy"],
                    "holdout_sharpe": None if np.isnan(e["holdout_sharpe"]) else round(e["holdout_sharpe"], 4),
                    "status": e["status"],
                }
                for e in leaderboard
            ],
        }
        out_path = output_path or os.path.join("Optimize", "strategy_selection.json")
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info(f"Selection results saved → {out_path}")
        print(f"  Full results saved to: {out_path}\n")
    else:
        print("\n  No valid strategies found — check logs for details.\n")

    return leaderboard


# ── Adaptive live-trading helpers ─────────────────────────────────────────────

_STRATEGY_UPDATE_FILE = os.path.join("Optimize", "strategy_update.json")


def _write_update_file(path, data):
    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to write strategy update file: {e}")


def run_selector_to_file(
    client,
    symbol,
    bar_length,
    tc,
    leverage,
    output_file=None,
    triggered_by="scheduled",
    selector_days=90,
    candidate_strategies=None,
    **selector_kwargs,
):
    """Run the selector on the last *selector_days* of data and write the result
    to *output_file* so the live trader can hot-swap without stopping.

    File status flow:
      "running"   — optimization in progress
      "ready"     — best strategy + params written; trader should apply
      "no_result" — optimization finished but no valid strategy found
      "error"     — unexpected crash
    After the trader applies the update it sets status → "applied".
    """
    out_path = output_file or _STRATEGY_UPDATE_FILE
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)

    now = datetime.utcnow()
    _write_update_file(out_path, {
        "status": "running",
        "triggered_by": triggered_by,
        "timestamp": now.isoformat(),
    })

    try:
        start_date = now - timedelta(days=selector_days)
        leaderboard = run_selector(
            client=client,
            start_date=start_date,
            end_date=now,
            symbol=symbol,
            bar_length=bar_length,
            tc=tc,
            leverage=leverage,
            candidate_strategies=candidate_strategies,
            **selector_kwargs,
        )

        valid = [
            e for e in leaderboard
            if e["status"] == "ok" and not np.isnan(e["holdout_sharpe"])
        ]
        if not valid:
            _write_update_file(out_path, {
                "status": "no_result",
                "triggered_by": triggered_by,
                "timestamp": datetime.utcnow().isoformat(),
            })
            logger.warning("Background selector: no valid strategy found.")
            return

        winner = valid[0]
        strategy_params = [
            v for k, v in zip(winner["param_names"], winner["best_params"])
            if k not in ("stop_loss_pct", "take_profit_pct")
        ]
        param_dict = dict(zip(winner["param_names"], winner["best_params"]))
        opt_sl = param_dict.get("stop_loss_pct")
        _write_update_file(out_path, {
            "status": "ready",
            "triggered_by": triggered_by,
            "timestamp": datetime.utcnow().isoformat(),
            "strategy": winner["strategy"],
            "params": strategy_params,
            "stop_loss_pct": round(float(opt_sl), 4) if opt_sl is not None else None,
            "holdout_sharpe": round(winner["holdout_sharpe"], 4),
        })
        logger.info(
            f"Strategy update ready: {winner['strategy']} "
            f"(holdout Sharpe {winner['holdout_sharpe']:.3f})"
        )

    except Exception as e:
        logger.error(f"Background selector failed: {e}", exc_info=True)
        _write_update_file(out_path, {
            "status": "error",
            "triggered_by": triggered_by,
            "timestamp": datetime.utcnow().isoformat(),
            "error": str(e),
        })
