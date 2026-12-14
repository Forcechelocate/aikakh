# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Monthly retraining script for Dara_Algo.

Downloads the latest data, reruns the optimizer with current Config.txt
settings, and saves best params to Configs/best_params.json.

Run manually:
    python Retrain_BN.py

Schedule via Windows Task Scheduler (monthly):
    Action: Start a program
    Program: C:\\path\\to\\venv\\Scripts\\python.exe
    Arguments: C:\\Data\\Projects\\Trading\\Dara_Algo\\Retrain_BN.py
    Start in: C:\\Data\\Projects\\Trading\\Dara_Algo
"""
import json
import logging
import os
from datetime import datetime

from binance import Client

import Logger
import Loading_Config
from Back_Testing import BackTesting
from Loading_Strategy import StrategyLoader

Path_Configs = "Configs"
BEST_PARAMS_FILE = os.path.join(Path_Configs, "best_params.json")
RETRAIN_LOG = os.path.join("Dev_Log", "retrain_history.log")

logger = logging.getLogger(__name__)


def _append_retrain_log(entry: str):
    try:
        with open(RETRAIN_LOG, "a", encoding="utf-8") as f:
            f.write(entry + "\n")
    except Exception as e:
        logger.warning(f"Could not write retrain log: {e}")


def _load_previous_params() -> dict | None:
    if not os.path.exists(BEST_PARAMS_FILE):
        return None
    try:
        with open(BEST_PARAMS_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _save_best_params(params: tuple, param_names: list, sharpe: float, run_dt: str):
    data = {
        "retrain_date": run_dt,
        "strategy": None,
        "sharpe": sharpe,
        "params": dict(zip(param_names, params)),
    }
    with open(BEST_PARAMS_FILE, "w") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Best params saved to {BEST_PARAMS_FILE}")


def run_retrain():
    Logger.setup_logging()
    run_dt = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    logger.info(f"=== Retraining started: {run_dt} ===")

    config = Loading_Config.load_config_from_text(
        os.path.join(Path_Configs, "Config.txt")
    )
    Loading_Config.validate_config(config)

    strategy = config.get("strategy", "EMA_ADX")
    symbol   = config.get("symbol", "BTCUSDT")

    opt_metric, opt_n_splits, opt_min_trades, opt_min_win_rate, opt_max_drawdown, \
    opt_warmup_bars, opt_max_workers, opt_min_valid_folds, opt_win_rate_floor, opt_min_data_bars = \
        Loading_Config.get_optimization_settings(config)
    opt_win_rate_penalty_mult, opt_drawdown_penalty_mult, opt_sharpe_penalty_mult = \
        Loading_Config.get_optimizer_penalty_settings(config)

    opt_sl_range, opt_tp_range = Loading_Config.get_risk_param_ranges(config)
    slippage_bps, funding_rate_per8h, holdout_frac = \
        Loading_Config.get_backtest_settings(config)
    vol_regime_window, vol_regime_multiplier = \
        Loading_Config.get_regime_filter_settings(config)

    start_date, end_date, symbol, bar_length, leverage, strategy, tc, test_days, \
    metric, _, _ = Loading_Config.prepare_data_from_config(
        config, Broker="Binance", mode="BackTesting"
    )

    api_key, secret_key = Loading_Config.load_api_keys()
    client = Client(api_key=api_key, api_secret=secret_key, tld="com", testnet=False)

    strategy_loader = StrategyLoader(os.path.join(Path_Configs, "strategies_config.json"))
    _, parameters_BT, param_ranges_BT = strategy_loader.process_strategy(strategy, False)
    param_ranges_BT["stop_loss_pct"]   = opt_sl_range
    param_ranges_BT["take_profit_pct"] = opt_tp_range

    bt = BackTesting(
        client=client, symbol=symbol, bar_length=bar_length,
        start=start_date, end=end_date, tc=tc, leverage=leverage,
        strategy=strategy, slippage_bps=slippage_bps,
        funding_rate_per8h=funding_rate_per8h,
        vol_regime_window=vol_regime_window,
        vol_regime_multiplier=vol_regime_multiplier,
    )

    new_params = bt.optimize_strategy_parallel(
        param_ranges_BT,
        metric=opt_metric,
        output_file=f"retrain_{strategy}_{datetime.utcnow().strftime('%Y%m%d')}.csv",
        max_workers=opt_max_workers,
        n_splits=opt_n_splits,
        min_trades=opt_min_trades,
        min_win_rate=opt_min_win_rate,
        max_drawdown_limit=opt_max_drawdown,
        warmup_bars=opt_warmup_bars,
        holdout_frac=holdout_frac,
        min_valid_folds=opt_min_valid_folds,
        win_rate_floor=opt_win_rate_floor,
        vol_regime_window=vol_regime_window,
        vol_regime_multiplier=vol_regime_multiplier,
        min_data_bars=opt_min_data_bars,
        win_rate_penalty_mult=opt_win_rate_penalty_mult,
        drawdown_penalty_mult=opt_drawdown_penalty_mult,
        sharpe_penalty_mult=opt_sharpe_penalty_mult,
    )

    if new_params is None:
        msg = f"[{run_dt}] RETRAIN FAILED — no valid params found for {strategy} on {symbol}"
        logger.error(msg)
        _append_retrain_log(msg)
        return

    # Compare against previous best
    prev = _load_previous_params()
    new_sharpe = float(
        bt.results_overview["mean_sharpe"].iloc[0]
        if not bt.results_overview.empty else 0.0
    )
    param_names = [
        col for col in bt.results_overview.columns
        if col not in {
            "performance", "mean_sharpe", "min_sharpe", "std_sharpe",
            "median_pnl", "max_drawdown", "win_rate", "num_trades", "n_valid_folds",
        }
    ]

    action = "DEPLOYED"
    if prev is not None:
        prev_sharpe = float(prev.get("sharpe", 0.0))
        threshold   = prev_sharpe * 0.90  # accept if >= 90% of previous
        if new_sharpe < threshold:
            action = "REJECTED"
            logger.warning(
                f"New params sharpe {new_sharpe:.3f} < 90% of previous {prev_sharpe:.3f} "
                f"({threshold:.3f}) — keeping old params."
            )
        else:
            logger.info(
                f"New params sharpe {new_sharpe:.3f} >= threshold {threshold:.3f} — deploying."
            )

    if action == "DEPLOYED":
        _save_best_params(new_params, param_names, new_sharpe, run_dt)

    log_entry = (
        f"[{run_dt}] strategy={strategy} symbol={symbol} "
        f"new_sharpe={new_sharpe:.4f} action={action} params={dict(zip(param_names, new_params))}"
    )
    _append_retrain_log(log_entry)
    logger.info(f"Retrain complete: {action}")


if __name__ == "__main__":
    run_retrain()
