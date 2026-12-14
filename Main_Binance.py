# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import json
import logging
import os

# Must be set before TensorFlow is imported anywhere in the import chain.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")   # suppress TF C++ INFO/WARNING/ERROR
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # suppress oneDNN floating-point notices

import pandas as pd

import Logger
import Loading_Config
from Back_Testing_ML_BN import ML_Strategies
import Strategy_Optimizer
import Strategy_Selector

logger = logging.getLogger(__name__)

from tkinter import TRUE
from Trader import FuturesTrader
from Broker_Binance import BinanceBrokerClient
from Broker_CCXT import CcxtBrokerClient
from Back_Testing import BackTesting
from Forecast_Testing import ForecastTesting
from Loading_Strategy import StrategyLoader
from Loading_ForecastModel import LoadingForecastModel
from Unsupervised_learning_trading_strategy import Unsupervised_learning_trading_strategy

from binance import Client

import logging
logging.captureWarnings(True)

Path_Configs ="Configs"
os.makedirs(Path_Configs, exist_ok=True)

# Kraken and Coinbase have no public sandbox (see Dev_Log/roadmap.md Phase 7)
# — flagged here so a testnet Perform_Trading attempt fails with a clear
# message instead of a cryptic ccxt error.
_NO_SANDBOX_BROKERS = {"Kraken", "Coinbase"}

def _save_backtest_result(strategy, bar_length, symbol, param_names, params_tuple, broker="Binance"):
    """Persist best BackTest params to Optimize/backtest_result.json for auto-load in trading mode.

    Non-Binance brokers get a broker-suffixed filename (backtest_result_<BROKER>.json)
    so a backtest run there can never be picked up by the live Binance trader's
    auto-load at startup (_load_saved_optimization always reads the unsuffixed
    file and is only reachable when broker == "Binance" — see run_binance()).
    """
    from datetime import datetime
    os.makedirs("Optimize", exist_ok=True)
    serialized = []
    for v in params_tuple:
        try:
            serialized.append(float(v))
        except (TypeError, ValueError):
            serialized.append(v)
    data = {
        "strategy": strategy,
        "bar_length": bar_length,
        "symbol": symbol,
        "broker": broker,
        "param_names": list(param_names),
        "best_params": serialized,
        "saved_at": datetime.utcnow().isoformat(),
    }
    filename = "backtest_result.json" if broker == "Binance" else f"backtest_result_{broker}.json"
    path = os.path.join("Optimize", filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Optimized params saved → {path}")


def _load_saved_optimization(config_strategy, bar_length, symbol, strategy_loader):
    """Return (strategy_name, params_tuple) from a saved selector or backtest result.

    Priority: strategy_selection.json (tournament) > backtest_result.json (single strategy).
    SL/TP are stripped — trader uses config values.
    Returns (None, None) on any mismatch or error.
    """
    def _build_params(strat, saved_dict):
        try:
            _, _, canonical_ranges = strategy_loader.process_strategy(strat)
            keys = [k for k in canonical_ranges
                    if k not in ("stop_loss_pct", "take_profit_pct")]
            missing = [k for k in keys if k not in saved_dict]
            if missing:
                logger.warning(f"Saved params missing keys for {strat}: {missing}")
                return None
            return tuple(saved_dict[k] for k in keys)
        except Exception as e:
            logger.warning(f"Could not build params for {strat}: {e}")
            return None

    # 1. Tournament winner (strategy_selection.json)
    sel_path = os.path.join("Optimize", "strategy_selection.json")
    if os.path.exists(sel_path):
        try:
            with open(sel_path) as f:
                data = json.load(f)
            if data.get("symbol") == symbol and data.get("bar_length") == bar_length:
                strat = data["recommended_strategy"]
                params = _build_params(strat, data["best_params"])
                if params is not None:
                    print(f"\n  [AUTO] Loaded selector winner: {strat}  "
                          f"(holdout Sharpe {data.get('holdout_sharpe', '?')})")
                    return strat, params
        except Exception as e:
            logger.warning(f"Could not load strategy_selection.json: {e}")

    # 2. Single-strategy backtest result (backtest_result.json)
    bt_path = os.path.join("Optimize", "backtest_result.json")
    if os.path.exists(bt_path):
        try:
            with open(bt_path) as f:
                data = json.load(f)
            if (data.get("symbol") == symbol
                    and data.get("bar_length") == bar_length
                    and data.get("strategy") == config_strategy):
                saved_dict = dict(zip(data["param_names"], data["best_params"]))
                params = _build_params(config_strategy, saved_dict)
                if params is not None:
                    print(f"\n  [AUTO] Loaded backtest result: {config_strategy} optimized params")
                    return config_strategy, params
        except Exception as e:
            logger.warning(f"Could not load backtest_result.json: {e}")

    return None, None


def run_binance():
    """Single entry point for every broker. Broker selection lives in
    Configs/Config.txt (broker=Binance|OKX|Bybit|MEXC|KuCoin|Kraken|
    Coinbase) — not a Python argument — so there is one config file and one
    place to switch exchanges. See Dev_Log/roadmap.md Phase 7.

    Binance supports every mode below (live/paper trading included). The
    other 6 brokers are ccxt-backed (Broker_CCXT.py) and currently support
    Perform_BackTesting / Perform_StrategySelection only — the guard right
    after control settings are read raises a clear error for anything else.
    """
    Logger.setup_logging()
    config = Loading_Config.load_config_from_text(os.path.join(Path_Configs, "Config.txt"))
    Loading_Config.validate_config(config)
    strategy_loader = StrategyLoader(os.path.join(Path_Configs,"strategies_config.json"))

    broker, market_type = Loading_Config.get_broker_settings(config)

    # Get control settings
    Optimize_All, Unsupervised_Learning, Perform_BackTesting, Perform_MLBackTesting, \
    Perform_MLFutureTesting, Print_Data, Perform_Forecasting, Perform_Tuner, \
    Perform_Trading, Perform_StrategySelection, Perform_Conv1DBackTesting \
    = Loading_Config.get_control_settings(config)

    if broker != "Binance":
        # Perform_Trading is supported for every broker (Phase 7.2) — the
        # 6 ccxt-backed brokers have never been exercised with real order
        # placement though (no live API keys tested end-to-end); see
        # Dev_Log/roadmap.md Phase 7.3 for the per-broker sandbox rollout
        # this still needs before it's trustworthy. ML/Forecast/Conv1D/
        # Optimize_All remain Binance-only.
        unsupported = {
            "Optimize_All": Optimize_All, "Unsupervised_Learning": Unsupervised_Learning,
            "Perform_MLBackTesting": Perform_MLBackTesting, "Perform_MLFutureTesting": Perform_MLFutureTesting,
            "Perform_Forecasting": Perform_Forecasting, "Perform_Tuner": Perform_Tuner,
            "Perform_Conv1DBackTesting": Perform_Conv1DBackTesting,
        }
        enabled_unsupported = [name for name, flag in unsupported.items() if flag]
        if enabled_unsupported:
            raise ValueError(
                f"broker={broker}: {', '.join(enabled_unsupported)} not supported yet "
                f"— only Perform_BackTesting and Perform_StrategySelection "
                f"(see Dev_Log/roadmap.md Phase 7.1). Set broker=Binance for this mode."
            )

    if Optimize_All:
        mode = "Optimize"
    elif Perform_StrategySelection:
        mode = "StrategySelection"
    elif Perform_BackTesting:
        mode = "BackTesting"
    elif Perform_MLBackTesting:
        mode = "MLBackTesting"
    elif Perform_MLFutureTesting:
        mode = "MLFutureTesting"
    elif Perform_Trading:
        mode = "LiveTrading"
    else:
        mode = "BackTesting"

    # Prepare data and get individual values
    start_date, end_date, symbol, bar_length, leverage, strategy, tc, test_days,metric , ForecastModelName ,\
    future_forecast_steps = Loading_Config.prepare_data_from_config(config,Broker=broker,mode=mode)

    opt_metric, opt_n_splits, opt_min_trades, opt_min_win_rate, opt_max_drawdown, opt_warmup_bars, opt_max_workers, opt_min_valid_folds, opt_win_rate_floor, opt_min_data_bars = Loading_Config.get_optimization_settings(config)
    selector_n_splits = Loading_Config.get_selector_n_splits(config)
    conv1d_mode, conv1d_confidence, conv1d_time_step, conv1d_direction_threshold, conv1d_epochs = Loading_Config.get_conv1d_settings(config)
    opt_win_rate_penalty_mult, opt_drawdown_penalty_mult, opt_sharpe_penalty_mult = Loading_Config.get_optimizer_penalty_settings(config)
    opt_sl_range, opt_tp_range = Loading_Config.get_risk_param_ranges(config)
    slippage_bps, funding_rate_per8h, holdout_frac = Loading_Config.get_backtest_settings(config)
    vol_regime_window, vol_regime_multiplier = Loading_Config.get_regime_filter_settings(config)

    # Dual-gate testnet/live resolution — generic, reused for every broker's
    # Perform_Trading below (allow_live_trading=False always forces testnet/
    # sandbox regardless of which keys are configured).
    use_testnet = Loading_Config.resolve_trading_environment(config)

    if broker == "Binance":
        api_key, secret_key = Loading_Config.load_api_keys()
        print(f"\nAttempt : Trying to connect to Binance ({'testnet' if use_testnet else 'LIVE'})...")
        client = Client(api_key=api_key, api_secret=secret_key, tld="com", testnet=use_testnet)
        print("Successfully connected to Binance!\n")
    else:
        client = None
        print(f"\n{broker} ({market_type}) — public market data only, no API keys needed for backtesting/selection.\n")

    # Non-Binance brokers get broker-suffixed Optimize/*.json filenames and
    # broker-prefixed plot/CSV names so a run there never collides with (or
    # is auto-loaded by) the live Binance bot's saved state. Binance keeps
    # the original unsuffixed/unprefixed names — zero behavior change.
    selection_file = "strategy_selection.json" if broker == "Binance" else f"strategy_selection_{broker}.json"
    plot_prefix = "" if broker == "Binance" else f"{broker}_"

################################################################################################################
    if Perform_StrategySelection:
        print("\n🏆 Running Strategy Selector: optimizing each candidate and ranking by holdout Sharpe.\n")
        print(f"  Using {selector_n_splits} CV folds (fast ranking). "
              f"BackTest will re-run winner with {opt_n_splits} folds for precise params.\n")
        candidate_strategies = Loading_Config.get_selection_strategies(config)
        Strategy_Selector.run_selector(
            client=client, start_date=start_date, end_date=end_date,
            symbol=symbol, bar_length=bar_length, tc=tc, leverage=leverage,
            candidate_strategies=candidate_strategies,
            opt_metric=opt_metric,
            opt_n_splits=selector_n_splits,          # fast folds for ranking
            opt_min_trades=opt_min_trades,
            opt_min_win_rate=opt_min_win_rate,
            opt_max_drawdown=opt_max_drawdown,
            opt_warmup_bars=opt_warmup_bars,
            opt_max_workers=opt_max_workers,
            opt_min_valid_folds=opt_min_valid_folds,
            opt_win_rate_floor=opt_win_rate_floor,
            opt_min_data_bars=opt_min_data_bars,
            opt_sl_range=opt_sl_range,
            opt_tp_range=opt_tp_range,
            win_rate_penalty_mult=opt_win_rate_penalty_mult,
            drawdown_penalty_mult=opt_drawdown_penalty_mult,
            sharpe_penalty_mult=opt_sharpe_penalty_mult,
            holdout_frac=holdout_frac,
            slippage_bps=slippage_bps,
            funding_rate_per8h=funding_rate_per8h,
            vol_regime_window=vol_regime_window,
            vol_regime_multiplier=vol_regime_multiplier,
            broker=broker,
            market_type=market_type,
            output_path=os.path.join("Optimize", selection_file),
        )

        # Auto-chain: if BackTesting is also enabled, run it on the selector winner
        # so precise params (opt_n_splits folds) are saved for trading auto-load.
        if Perform_BackTesting:
            sel_path = os.path.join("Optimize", selection_file)
            try:
                with open(sel_path) as f:
                    sel_data = json.load(f)
                if (sel_data.get("symbol") == symbol
                        and sel_data.get("bar_length") == bar_length
                        and sel_data.get("recommended_strategy")):
                    winner = sel_data["recommended_strategy"]
                    print(f"\n{'='*62}")
                    print(f"  AUTO-CHAIN: Running full BackTest on selector winner: {winner}")
                    print(f"  Using {opt_n_splits} folds for precise parameter search.")
                    print(f"{'='*62}\n")
                    strategy = winner          # override config strategy with winner
            except Exception as e:
                logger.warning(f"Could not read selector result for auto-chain: {e}")

################################################################################################################
    if Optimize_All:
        print("\n🚀 Running optimizer: Evaluating multiple strategies and bar lengths to identify the top-performing configuration by Sharpe ratio.\n")
        Strategy_Optimizer.run_optimizer(client=client,start_date=start_date, end_date=end_date,symbol=symbol,tc=tc, \
                                         leverage=leverage,metric=metric, Print_Data = Print_Data)

################################################################################################################  
    if Unsupervised_Learning:
        print("\n Unsupervised Learning Trading Strategy")
        Unsupervised_learning_trading_strategy()

################################################################################################################   
    if Perform_BackTesting:
        print("\nFutures Back Testing is enabled\n")

        description, parameters_BT, param_ranges_BT = strategy_loader.process_strategy(strategy, Print_Data)

        # Inject global risk ranges from config (override any strategy-level defaults)
        param_ranges_BT["stop_loss_pct"] = opt_sl_range
        param_ranges_BT["take_profit_pct"] = opt_tp_range

        print(f"\nStrategy: {strategy}")
        print(f"Description: {description}")
        print(f"Parameters Back Testing: {parameters_BT}")
        print(f"Parameter Ranges: {param_ranges_BT}\n")
        
        backtesting = BackTesting(
            client=client,
            symbol=symbol,
            bar_length=bar_length,
            start=start_date,
            end=end_date,
            tc=tc,
            leverage=leverage,
            strategy=strategy,
            slippage_bps=slippage_bps,
            funding_rate_per8h=funding_rate_per8h,
            vol_regime_window=vol_regime_window,
            vol_regime_multiplier=vol_regime_multiplier,
            broker=broker,
            market_type=market_type,
        )

        # Initial backtest with default indicator parameters only
        default_parameters_BT = parameters_BT
        backtesting.test_strategy(parameters_BT)
        backtesting.add_leverage(leverage=leverage)
        backtesting.plot_strategy_comparison(
            leverage=True,
            plot_name=f"{plot_prefix}{symbol}_{strategy}"
        )
        backtesting.plot_all_indicators(
            plot_name=f"{plot_prefix}{symbol}_{strategy}",
            Print_Data=Print_Data
        )
        print(backtesting.results.trades.value_counts())

        # Optimization: indicator params + SL/TP params
        parameters_BT = backtesting.optimize_strategy_parallel(
            param_ranges_BT,
            metric=opt_metric,
            output_file=f"{plot_prefix}{strategy}_optimize_results.csv",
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

        if parameters_BT is None:
            print("No optimized parameters found — falling back to default parameters.")
            parameters_BT = default_parameters_BT
            backtesting.test_strategy(parameters_BT)

        # Do NOT call test_strategy(parameters_BT) here when optimized.
        # find_best_strategy() already ran the correct final backtest
        # with indicator params separated from SL/TP.

        _save_backtest_result(strategy, bar_length, symbol,
                              list(param_ranges_BT.keys()), parameters_BT, broker=broker)

        backtesting.add_leverage(leverage=leverage)

        backtesting.plot_strategy_comparison(
            leverage=True,
            plot_name=f"WOpt_{plot_prefix}{symbol}_{strategy}"
        )

        backtesting.plot_all_indicators(
            plot_name=f"WOpt_{plot_prefix}{symbol}_{strategy}",
            Print_Data=Print_Data
        )

        print(backtesting.results.trades.value_counts())
################################################################################################################   
    if Perform_Conv1DBackTesting:
        print("\n🧠 Conv1D Signal Strategy: training direction-classification model...\n")
        conv1d_ml = ML_Strategies(client=client, symbol=symbol, bar_length=bar_length,
                                  start=start_date, end=end_date, tc=tc)
        conv1d_ml.run_conv1d_signal_strategy(
            time_step=conv1d_time_step,
            direction_threshold=conv1d_direction_threshold,
            confidence_threshold=conv1d_confidence,
            epochs=conv1d_epochs,
        )

    if (Perform_MLBackTesting):
        ml_strategy = ML_Strategies(client=client, symbol=symbol, bar_length=bar_length,
                                    start=start_date, end=end_date, tc=tc)

        # Step 1: Feature engineering
        ml_strategy.ML_Strategy(CFModel=None, parameters=None)

        # Step 2: Train model
        ml_strategy.run_model(model_type='rf') #xgb

        # Step 3 (Optional): Run backtesting with `backtesting.py` Strategy
        ml_strategy.run_backtesting_strategy()

        # Step 4: Plot performance with leverage
        ml_strategy.plot_performance(leverage=leverage)

    if Perform_MLFutureTesting:
        ml = ML_Strategies(
            client=client,
            symbol=symbol,
            bar_length=bar_length,
            start=start_date,
            end=end_date,
            tc=tc
        )

        ml.ML_Strategy(CFModel=None, parameters=None)

        # 1) Conv1D
        forecast_df_conv1d = ml.run_future_prediction_conv1d_binance(
            future_steps=48,
            eval_h=24,
            n_trials=30,
            skip_tuning_if_best_exists=False,
            window_size=3000,
            step_size=750,
            wfv_test_slice=50,
            wfv_max_epochs=8,
            wfv_patience=2,
            enable_eager_debug=False,
            final_epochs=20,
            global_seed=42,
            output_dir="Forecasts",
        )

        # 2) Transformer
        forecast_df_tr = ml.run_future_prediction_transformer_binance_optuna(
            future_steps=48,
            eval_h=24,
            n_trials=30,
            skip_tuning_if_best_exists=False,
            window_size=3000,
            step_size=750,
            wfv_test_slice=50,
            wfv_max_epochs=8,
            wfv_patience=2,
            final_epochs=20,
            global_seed=42,
            enable_eager_debug=False,
            output_dir="Forecasts",
        )

        print("Conv1D forecast head:\n", forecast_df_conv1d.head())
        print("Transformer forecast head:\n", forecast_df_tr.head())
################################################################################################################   
    if (Perform_Forecasting) :
        print("\nFutures Forecast Testing is enabled\n")

        model_loader = LoadingForecastModel(os.path.join(Path_Configs,"forecast_models_config.json"))
        description, parameters_F, param_ranges_F = model_loader.process_model(ForecastModelName)

        model_loader.print_model_details(ForecastModelName)
        forecast_testing = ForecastTesting(client=client, symbol=symbol, bar_length=bar_length,
                                start=start_date, end=end_date, tc=tc,leverage=leverage, strategy=strategy
                                ,future_forecast_steps=future_forecast_steps)
        
        forecast_testing.Forecast_price(ForecastModelName,parameters_F,param_ranges_F,Perform_Tuner) 

################################################################################################################   
    if Perform_Trading:
        # Prepare trade parameters
        loading_from_date,Today,stop_trade_date, minimum_future_trade_value, trade_value, max_trades, position,\
        stop_loss_pct ,Total_stop_loss, Total_Take_Profit ,Position_Long,Position_Neutral,Position_Short= \
        Loading_Config.prepare_trade_from_config(config)
        risk_per_trade, max_daily_loss_pct, max_total_drawdown = \
        Loading_Config.get_risk_management_settings(config)
        perf_monitor_trades, perf_monitor_min_win_rate, perf_monitor_no_trade_bars = \
        Loading_Config.get_performance_monitor_settings(config)
        adaptive_reselect_hours = Loading_Config.get_adaptive_settings(config)

        # Bundle all optimisation settings so the background selector thread
        # can re-run with the exact same config as the manual selector mode.
        opt_settings = {
            "tc": tc,
            "selector_days": test_days,
            "candidate_strategies": Loading_Config.get_selection_strategies(config),
            "metric": opt_metric,
            "n_splits": opt_n_splits,
            "min_trades": opt_min_trades,
            "min_win_rate": opt_min_win_rate,
            "max_drawdown": opt_max_drawdown,
            "warmup_bars": opt_warmup_bars,
            "max_workers": opt_max_workers,
            "min_valid_folds": opt_min_valid_folds,
            "win_rate_floor": opt_win_rate_floor,
            "min_data_bars": opt_min_data_bars,
            "sl_range": opt_sl_range,
            "tp_range": opt_tp_range,
            "win_rate_penalty_mult": opt_win_rate_penalty_mult,
            "drawdown_penalty_mult": opt_drawdown_penalty_mult,
            "sharpe_penalty_mult": opt_sharpe_penalty_mult,
            "holdout_frac": holdout_frac,
            "slippage_bps": slippage_bps,
            "funding_rate_per8h": funding_rate_per8h,
            "vol_regime_window": vol_regime_window,
            "vol_regime_multiplier": vol_regime_multiplier,
        }

        if broker == "Binance":
            broker_client = BinanceBrokerClient(api_key=api_key, api_secret=secret_key, testnet=use_testnet)
        else:
            if market_type != "future":
                raise ValueError(
                    f"broker={broker}: Perform_Trading requires market_type=future — "
                    f"the trading engine assumes leverage/short-position semantics that "
                    f"{broker}'s spot market doesn't support. This bot doesn't do spot trading."
                )
            if use_testnet and broker in _NO_SANDBOX_BROKERS:
                logger.warning(
                    f"{broker} has no public sandbox — testnet paper trading is not "
                    f"actually available here. allow_live_trading=False will still force "
                    f"testnet=True below, which will likely fail at connection time."
                )
            trade_api_key, trade_api_secret = Loading_Config.load_api_keys(broker=broker)
            broker_client = CcxtBrokerClient(broker=broker, market_type=market_type,
                                             api_key=trade_api_key, api_secret=trade_api_secret,
                                             sandbox=use_testnet)

        current_price = broker_client.get_ticker_price(symbol)

        logger.info("Start Trading")

        # Risk-based position sizing: risk 1% of balance per trade (default)
        # Falls back to fixed trade_value when risk_per_trade=0
        if risk_per_trade > 0 and stop_loss_pct > 0:
            account_balance = broker_client.get_balance("USDT")
            units = (account_balance * risk_per_trade) / (current_price * stop_loss_pct)
            logger.info(
                f"Risk sizing: balance={account_balance:.2f} USDT, "
                f"risk={risk_per_trade*100:.1f}%, SL={stop_loss_pct*100:.1f}% "
                f"→ units={units:.4f}"
            )
        else:
            units = trade_value / current_price
            logger.info(f"Fixed sizing: trade_value={trade_value}, price={current_price} → units={units:.4f}")

        units = round(units, 3)
        logger.info(f"units = {units}")

        # Auto-load saved optimization result (selector winner > backtest result > config default)
        loaded_strategy, loaded_params = _load_saved_optimization(
            strategy, bar_length, symbol, strategy_loader)
        if loaded_params is not None:
            strategy = loaded_strategy
        description, parameters, param_ranges = strategy_loader.process_strategy(strategy)
        if loaded_params is not None:
            parameters = loaded_params
            print(f"  Parameters (auto-loaded): {parameters}")
        else:
            print(f"  [WARN] No saved optimization found — using default params for {strategy}.")
        print(f"Strategy: {strategy}")
        print(f"Description: {description}")
        strategy_loader.print_strategy_details(strategy)

        trade_value_check = units * current_price
        if trade_value_check < minimum_future_trade_value:
            min_required_units = minimum_future_trade_value / current_price
            logger.warning(
                f"Computed trade value {trade_value_check:.2f} USDT is below minimum "
                f"{minimum_future_trade_value}. Adjust risk_per_trade or account balance. "
                f"Min required units: {min_required_units:.4f}"
            )
        else:
            trader = FuturesTrader(broker=broker_client, broker_name=broker, symbol=symbol,
                                bar_length=bar_length, parameters=parameters,
                                units=units, stop_trade_date=stop_trade_date, Total_stop_loss=Total_stop_loss, stop_loss_pct=stop_loss_pct,
                                Total_Take_Profit=Total_Take_Profit, Position_Long=Position_Long, Position_Neutral=Position_Neutral,
                                Position_Short=Position_Short, max_trades=max_trades, position=position, leverage=leverage, strategy=strategy,
                                use_testnet=use_testnet, market_type=market_type,
                                vol_regime_window=vol_regime_window, vol_regime_multiplier=vol_regime_multiplier,
                                max_daily_loss_pct=max_daily_loss_pct, max_total_drawdown=max_total_drawdown,
                                perf_monitor_trades=perf_monitor_trades,
                                perf_monitor_min_win_rate=perf_monitor_min_win_rate,
                                perf_monitor_no_trade_bars=perf_monitor_no_trade_bars,
                                adaptive_reselect_hours=adaptive_reselect_hours,
                                opt_settings=opt_settings,
                                conv1d_mode=conv1d_mode,
                                conv1d_confidence=conv1d_confidence,
                                conv1d_time_step=conv1d_time_step)
            trader.start_trading(historical_days=loading_from_date)

            if hasattr(trader, 'Rep_Trade') and isinstance(trader.Rep_Trade, pd.DataFrame) and not trader.Rep_Trade.empty:
                print(trader.prepared_data.tail(trader.N_trades))
                print('\n' * 2)
                Report_Trades = trader.Rep_Trade.copy()
                Report_Trades['time'] = pd.to_datetime(Report_Trades['time'], unit='ms').dt.strftime('%Y-%m-%d %H:%M')
                columns_order = ['time'] + [col for col in Report_Trades.columns if col != 'time']
                Report_Trades = Report_Trades[columns_order]
                print(Report_Trades)

            separator = "-" * 70
            print("\n" * 2 + separator)
            print(f"| {'Final Trade Report'.center(66)} |")
            print(separator)
            print(f"| Trade Number          : {trader.N_trades:<42} |")
            print(f"| Cumulative Profit     : {trader.cum_profits:<42} |")
            print(separator + "\n")        

            # Uncomment to check account info
            # client.get_account()