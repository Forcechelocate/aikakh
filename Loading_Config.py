from datetime import datetime, timedelta
from tabulate import tabulate
import math
import os
import warnings

def load_config_from_text(filename):
    config = {}
    with open(filename, 'r') as file:
        for line in file:
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                continue
            if '=' in stripped:
                key, value = stripped.split('=', 1)
                value = value.split('#')[0].strip()  # strip inline comments
                config[key.strip()] = value
    return config

_REQUIRED_KEYS = {"symbol", "bar_length", "leverage", "strategy"}

# Multi-broker support (see Dev_Log/roadmap.md Phase 7).
# "Binance" keeps using the existing python-binance execution path unchanged;
# the rest route through Broker_CCXT.py — both wired into Trader.py (Phase 7.2).
_KNOWN_BROKERS = {"Binance", "OKX", "Bybit", "MEXC", "KuCoin", "Kraken", "Coinbase"}
_SPOT_ONLY_BROKERS = {"Kraken", "Coinbase"}

_VALID_BAR_LENGTHS = {
    "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h",
    "6h", "8h", "12h", "1d", "3d", "1w", "1M",
}

_KNOWN_KEYS = {
    # control
    "Optimize_All", "Unsupervised_Learning", "Perform_BackTesting",
    "Perform_MLBackTesting", "Perform_MLFutureTesting", "Print_Data",
    "Perform_Forecasting", "Perform_Tuner", "Perform_Trading",
    "Perform_StrategySelection", "selection_strategies",
    # data / strategy
    "symbol", "bar_length", "leverage", "strategy", "tc", "test_days",
    "metric", "ForecastModelName", "FutureForecastSteps",
    # optimization
    "opt_metric", "opt_n_splits", "opt_min_trades", "opt_min_win_rate",
    "opt_max_drawdown", "opt_warmup_bars", "opt_max_workers",
    "opt_min_valid_folds", "opt_win_rate_floor", "opt_min_data_bars",
    "opt_sl_range", "opt_tp_range",
    "opt_win_rate_penalty_mult", "opt_drawdown_penalty_mult", "opt_sharpe_penalty_mult",
    # backtest cost / holdout / regime filter
    "holdout_frac", "slippage_bps", "funding_rate_per8h",
    "vol_regime_window", "vol_regime_multiplier",
    # live trading
    "allow_live_trading", "history_days", "trade_hours",
    "minimum_future_trade_value", "trade_value", "max_trades", "position",
    "stop_loss_pct", "Total_stop_loss", "Total_Take_Profit",
    "Position_Long", "Position_Neutral", "Position_Short",
    # risk management
    "risk_per_trade", "max_daily_loss_pct", "max_total_drawdown",
    # performance monitor
    "perf_monitor_trades", "perf_monitor_min_win_rate", "perf_monitor_no_trade_bars",
    # adaptive re-selection
    "adaptive_reselect_hours",
    # selector-specific
    "selector_n_splits",
    # Conv1D ML filter
    "Perform_Conv1DBackTesting",
    "conv1d_mode", "conv1d_confidence_threshold",
    "conv1d_time_step", "conv1d_direction_threshold", "conv1d_epochs",
    # broker selection (Phase 0 — optional, defaults preserve current Binance behavior)
    "broker", "market_type",
}


def validate_config(config):
    """Fail-fast validation of Config.txt values.

    Raises ValueError for missing or invalid required keys.
    Emits UserWarning for unrecognised keys (likely typos).
    """
    errors = []

    for key in _REQUIRED_KEYS:
        if key not in config:
            errors.append(f"required key '{key}' is missing")

    if errors:
        raise ValueError(
            "Config.txt validation failed:\n  " + "\n  ".join(errors)
        )

    for key in config:
        if key not in _KNOWN_KEYS:
            warnings.warn(
                f"Unknown config key '{key}' — check for typos in Config.txt",
                UserWarning,
                stacklevel=2,
            )

    bar_length = config.get("bar_length", "")
    if bar_length not in _VALID_BAR_LENGTHS:
        raise ValueError(
            f"Invalid bar_length='{bar_length}'. "
            f"Must be one of: {sorted(_VALID_BAR_LENGTHS)}"
        )

    leverage_str = config.get("leverage", "")
    try:
        lev = int(leverage_str)
        if lev < 1 or lev > 125:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(
            f"Invalid leverage='{leverage_str}': must be an integer between 1 and 125"
        )

    tc_str = config.get("tc", None)
    if tc_str is not None:
        try:
            float(tc_str)
        except (ValueError, TypeError):
            raise ValueError(f"Invalid tc='{tc_str}': must be a number")

    test_days_str = config.get("test_days", None)
    if test_days_str is not None:
        try:
            if int(test_days_str) <= 0:
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(f"Invalid test_days='{test_days_str}': must be a positive integer")

    holdout_str = config.get("holdout_frac", None)
    if holdout_str is not None:
        try:
            hf = float(holdout_str)
            if hf < 0.0 or hf > 0.5:
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid holdout_frac='{holdout_str}': must be between 0.0 and 0.5"
            )

    splits_str = config.get("opt_n_splits", None)
    if splits_str is not None:
        try:
            if int(splits_str) < 2:
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid opt_n_splits='{splits_str}': must be an integer >= 2"
            )

    sl_str = config.get("stop_loss_pct", None)
    if sl_str is not None:
        try:
            sl = float(sl_str)
            if sl <= 0.0 or sl >= 0.20:
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid stop_loss_pct='{sl_str}': must be between 0.0 and 0.20 (exclusive)"
            )

    broker = config.get("broker", "Binance")
    if broker not in _KNOWN_BROKERS:
        raise ValueError(
            f"Invalid broker='{broker}'. Must be one of: {sorted(_KNOWN_BROKERS)}"
        )

    market_type = config.get("market_type", "future")
    if market_type not in ("spot", "future"):
        raise ValueError(f"Invalid market_type='{market_type}': must be 'spot' or 'future'")

    if market_type == "future" and broker in _SPOT_ONLY_BROKERS:
        raise ValueError(
            f"{broker} is spot-only in this bot (no futures/perpetual support). "
            f"Set market_type=spot in this config file."
        )


def get_broker_settings(config):
    """Return (broker, market_type). Defaults to ('Binance', 'future') so any
    Config.txt without these keys behaves exactly as before Phase 0.
    """
    return config.get("broker", "Binance"), config.get("market_type", "future")


def get_control_settings(config):
    # Extract control settings
    Optimize_All = config.get("Optimize_All", "False").lower() == "true"
    Unsupervised_Learning = config.get("Unsupervised_Learning", "False").lower() == "true"
    Perform_BackTesting = config.get("Perform_BackTesting", "False").lower() == "true"
    Perform_MLBackTesting = config.get("Perform_MLBackTesting", "False").lower() == "true"
    Perform_MLFutureTesting = config.get("Perform_MLFutureTesting", "False").lower() == "true"
    Print_Data = config.get("Print_Data", "False").lower() == "true"
    Perform_Forecasting = config.get("Perform_Forecasting", "False").lower() == "true"
    Perform_Tuner = config.get("Perform_Tuner", "False").lower() == "true"
    Perform_Trading = config.get("Perform_Trading", "False").lower() == "true"
    Perform_StrategySelection  = config.get("Perform_StrategySelection",  "False").lower() == "true"
    Perform_Conv1DBackTesting  = config.get("Perform_Conv1DBackTesting",  "False").lower() == "true"

    return Optimize_All, Unsupervised_Learning, Perform_BackTesting, Perform_MLBackTesting, \
           Perform_MLFutureTesting, Print_Data, Perform_Forecasting, Perform_Tuner, \
           Perform_Trading, Perform_StrategySelection, Perform_Conv1DBackTesting


def get_selection_strategies(config):
    """Return the list of candidate strategies for the selector, or None for defaults."""
    raw = config.get("selection_strategies", "").strip()
    if not raw:
        return None
    return [s.strip() for s in raw.split(",") if s.strip()]

def print_config_values(symbol, bar_length, leverage, strategy, tc, test_days):
    print("\nIndividual Values:")
    print(f"Symbol: {symbol}")
    print(f"Bar Length: {bar_length}")
    print(f"Leverage: {leverage}")
    print(f"Strategy: {strategy}")
    print(f"Trading Costs: {tc:.5f}")
    print(f"Days: {test_days}")

def prepare_data_from_config(config,Broker,mode):
    # Extract and convert values
    symbol = config.get("symbol", "BTCUSDT")
    bar_length = config.get("bar_length", "15m")
    leverage = int(config.get("leverage", 10))
    strategy = config.get("strategy", "RSI")
    tc = float(config.get("tc", -0.00085))
    test_days = int(config.get("test_days", 120))
    metric = config.get("metric", "Sharpe")
    ForecastModelName=config.get("ForecastModelName", "ARIMA") 
    future_forecast_steps=int(config.get("FutureForecastSteps", 50))
    
    # Define time Period
    Today = datetime.utcnow()
    historical_days = timedelta(days=test_days)
    start_date = Today - historical_days
    end_date = Today 

    # Prepare data
    input_data = [
        ["Broker", Broker],
        ["mode", mode],
        ["Symbol", symbol],
        ["Bar Length", bar_length],
        ["Leverage", leverage],
        ["Strategy", strategy],
        ["Trading Costs", f"{tc:.5f}"],
        ["Start Date", start_date.strftime('%Y-%m-%d %H:%M')],
        ["End Date", end_date.strftime('%Y-%m-%d %H:%M')],
        ["Metric", metric],
        ["Forecast Model Name", ForecastModelName]
    ]

    # Print table
    print_data_table(input_data)

    return start_date, end_date, symbol, bar_length, leverage, strategy, tc, test_days,metric,ForecastModelName,future_forecast_steps

def prepare_trade_from_config(config):
    # Extract and convert values
    history_days = int(config.get("history_days", 10))  # Default to 120 hours if not set
    trade_hours = float(config.get("trade_hours", 24))  # Default to 120 hours if not set
    minimum_future_trade_value = float(config.get("minimum_future_trade_value", 100))
    trade_value = float(config.get("trade_value", 250.0))
    max_trades = int(config.get("max_trades", 100))
    position = int(config.get("position", 0))
    stop_loss_pct = float(config.get("stop_loss_pct", 0.02))
    Total_stop_loss = float(config.get("Total_stop_loss", 200))
    Total_Take_Profit = float(config.get("Total_Take_Profit", 200))
    Position_Long = config.get("Position_Long", "True").lower() == "true"
    Position_Neutral = config.get("Position_Neutral", "True").lower() == "true"
    Position_Short = config.get("Position_Short", "True").lower() == "true"

    # Define time Period
    Today = datetime.utcnow()
    history_days = timedelta(days=history_days)
    loading_from_date = Today - history_days
    trading_period = timedelta(hours=trade_hours)
    stop_trade_date = Today + trading_period
    
    # Prepare trade data
    trade_data = [
        ["Minimum Future Trade Value", f"{minimum_future_trade_value:.2f}"],
        ["Trade Value", f"{trade_value:.2f}"],
        ["Number of Trades", max_trades],
        ["Position", position],
        ["Stop Loss Percentage", f"{stop_loss_pct:.2f}"],
        ["Total Stop Loss", f"{Total_stop_loss:.2f}"],
        ["Total PnL Target", f"{Total_Take_Profit:.2f}"],
        ["Historical Period", f"{history_days}"],
        ["loading from Date", loading_from_date.strftime('%Y-%m-%d %H:%M')],
        ["Trade Start Date", Today.strftime('%Y-%m-%d %H:%M')],
        ["Trade Stop Date", stop_trade_date.strftime('%Y-%m-%d %H:%M')],
        ["Position_Long", Position_Long],
        ["Position_Neutral", Position_Neutral],
        ["Position_Short", Position_Short],
    ]

    # Print table
    print_data_table(trade_data)

    return  loading_from_date,Today,stop_trade_date, minimum_future_trade_value, trade_value, max_trades,\
            position, stop_loss_pct,Total_stop_loss,Total_Take_Profit,Position_Long,Position_Neutral,Position_Short

def load_api_keys(filename=None, broker="Binance"):
    """Read a 2-line key file: API key on line 1, secret on line 2.

    Binance keeps using Configs/KEY.txt (unchanged, default when broker is
    omitted). Other brokers default to Configs/KEY_<BROKER>.txt (already
    gitignored via the Configs/KEY_*.txt pattern) — e.g. Configs/KEY_OKX.txt.
    Pass filename explicitly to override either default.
    """
    if filename:
        key_file = filename
    elif broker == "Binance":
        key_file = os.path.join("Configs", "KEY.txt")
    else:
        key_file = os.path.join("Configs", f"KEY_{broker}.txt")
    with open(key_file, 'r') as f:
        api_key = f.readline().strip()
        secret_key = f.readline().strip()
    return api_key, secret_key


def resolve_trading_environment(config):
    cfg_live = config.get("allow_live_trading", "False").strip().lower() == "true"
    if cfg_live:
        print("\n*** LIVE TRADING MODE — real funds at risk ***\n")
        return False  # testnet=False → live
    return True  # testnet=True → safe default

def print_data_table(data):
    print("\n")
    print(tabulate(data, headers=["Parameter", "Value"], tablefmt="grid"))
    
def round_up(value, decimals=3):
    factor = 10 ** decimals
    return math.ceil(value * factor) / factor


def get_regime_filter_settings(config):
    vol_regime_window = int(config.get("vol_regime_window", 0))
    vol_regime_multiplier = float(config.get("vol_regime_multiplier", 2.0))
    return vol_regime_window, vol_regime_multiplier


def get_backtest_settings(config):
    slippage_bps = float(config.get("slippage_bps", 0.5))
    funding_rate_per8h = float(config.get("funding_rate_per8h", 0.0001))
    holdout_frac = float(config.get("holdout_frac", 0.30))
    return slippage_bps, funding_rate_per8h, holdout_frac

def get_optimization_settings(config):
    opt_metric = config.get("opt_metric", "Robust")
    opt_n_splits = int(config.get("opt_n_splits", 4))
    opt_min_trades = int(config.get("opt_min_trades", 10))
    opt_min_win_rate = float(config.get("opt_min_win_rate", 0.35))
    opt_max_drawdown = float(config.get("opt_max_drawdown", -0.70))
    opt_warmup_bars = int(config.get("opt_warmup_bars", 100))
    opt_min_valid_folds = int(config.get("opt_min_valid_folds", 1))
    opt_win_rate_floor = float(config.get("opt_win_rate_floor", 0.25))
    opt_min_data_bars = int(config.get("opt_min_data_bars", 200))

    max_workers_val = config.get("opt_max_workers", "None")
    opt_max_workers = None if max_workers_val == "None" else int(max_workers_val)

    return (
        opt_metric,
        opt_n_splits,
        opt_min_trades,
        opt_min_win_rate,
        opt_max_drawdown,
        opt_warmup_bars,
        opt_max_workers,
        opt_min_valid_folds,
        opt_win_rate_floor,
        opt_min_data_bars,
    )


def get_optimizer_penalty_settings(config):
    win_rate_penalty_mult  = float(config.get("opt_win_rate_penalty_mult",  2.0))
    drawdown_penalty_mult  = float(config.get("opt_drawdown_penalty_mult",  1.0))
    sharpe_penalty_mult    = float(config.get("opt_sharpe_penalty_mult",    0.5))
    return win_rate_penalty_mult, drawdown_penalty_mult, sharpe_penalty_mult

def get_risk_management_settings(config):
    risk_per_trade      = float(config.get("risk_per_trade",      0.01))
    max_daily_loss_pct  = float(config.get("max_daily_loss_pct",  0.03))
    max_total_drawdown  = float(config.get("max_total_drawdown",  0.15))
    return risk_per_trade, max_daily_loss_pct, max_total_drawdown


def get_performance_monitor_settings(config):
    perf_monitor_trades        = int(config.get("perf_monitor_trades",        10))
    perf_monitor_min_win_rate  = float(config.get("perf_monitor_min_win_rate", 0.40))
    perf_monitor_no_trade_bars = int(config.get("perf_monitor_no_trade_bars", 100))
    return perf_monitor_trades, perf_monitor_min_win_rate, perf_monitor_no_trade_bars


def get_adaptive_settings(config):
    """Hours between automatic background re-selections. 0 = time-based schedule disabled."""
    return float(config.get("adaptive_reselect_hours", 6))


def get_selector_n_splits(config):
    """CV folds used by the Strategy Selector (fewer than opt_n_splits for speed).
    Defaults to 2 — enough to rank strategies, half the compute of a full backtest."""
    return int(config.get("selector_n_splits", 2))


def get_conv1d_settings(config):
    """Return Conv1D ML filter settings."""
    conv1d_mode                = config.get("conv1d_mode", "off").strip().lower()
    conv1d_confidence          = float(config.get("conv1d_confidence_threshold", 0.55))
    conv1d_time_step           = int(config.get("conv1d_time_step", 60))
    conv1d_direction_threshold = float(config.get("conv1d_direction_threshold", 0.001))
    conv1d_epochs              = int(config.get("conv1d_epochs", 20))
    return conv1d_mode, conv1d_confidence, conv1d_time_step, conv1d_direction_threshold, conv1d_epochs


def get_risk_param_ranges(config):
    def _parse(val_str, default):
        try:
            parts = [float(x.strip()) for x in val_str.split(",")]
            if len(parts) != 3:
                raise ValueError
            start, stop, step = parts
            n = int(round((stop - start) / step))
            return [round(start + i * step, 10) for i in range(n)]
        except Exception:
            return default

    sl_str = config.get("opt_sl_range", "0.02,0.04,0.01")
    tp_str = config.get("opt_tp_range", "0.05,0.15,0.04")

    sl_range = _parse(sl_str, [0.02, 0.03, 0.04])
    tp_range = _parse(tp_str, [0.05, 0.09, 0.13])

    return sl_range, tp_range