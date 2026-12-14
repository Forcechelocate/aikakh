# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
import csv
import json
import logging
import os
import threading
import time
from datetime import datetime, date

import numpy as np
import pandas as pd

import Telegram_Alerts
from Back_Testing import get_strategy_function
from Broker_Base import BrokerAPIError, InsufficientMarginError, RateLimitError

logger = logging.getLogger(__name__)

_NO_PARAM_STRATEGIES = {"OBV", "Volume_delta", "Simple_Pivot_Points"}

_STATE_FILE = "trader_state.json"
_JOURNAL_FILE = os.path.join("Dev_Log", "trade_journal.csv")
_JOURNAL_COLUMNS = [
    "timestamp_utc", "symbol", "bar_length", "strategy",
    "action", "price", "units", "profit", "cum_profit", "stop_loss_price",
]


class FuturesTrader:
    """Broker-agnostic live/paper trading engine. Talks only to a BrokerClient
    (Broker_Binance.BinanceBrokerClient or Broker_CCXT.CcxtBrokerClient) —
    never to python-binance or ccxt directly — so the same engine runs on
    any broker with an adapter. See Dev_Log/roadmap.md Phase 7.2.
    """

    def __init__(self, broker, broker_name, symbol, bar_length, parameters, units,
                 stop_trade_date, Total_stop_loss, stop_loss_pct, Total_Take_Profit,
                 Position_Long, Position_Neutral, Position_Short,
                 max_trades=100, position=0, leverage=5, strategy="PV",
                 use_testnet=True, market_type="future",
                 vol_regime_window=0, vol_regime_multiplier=2.0,
                 max_daily_loss_pct=0.03, max_total_drawdown=0.15,
                 perf_monitor_trades=10, perf_monitor_min_win_rate=0.40,
                 perf_monitor_no_trade_bars=100,
                 adaptive_reselect_hours=6, opt_settings=None,
                 conv1d_mode="off", conv1d_confidence=0.55, conv1d_time_step=60):

        self.broker = broker            # BrokerClient instance — the only exchange touchpoint
        self.broker_name = broker_name  # "Binance" | "OKX" | ... — for display + background selector
        self.market_type = market_type
        self.symbol = symbol
        self.bar_length = bar_length
        self.available_intervals = [
            "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h",
            "6h", "8h", "12h", "1d", "3d", "1w", "1M",
        ]
        self.units = round(units, 3)
        self.position = position
        self.leverage = leverage
        self.cum_profits = 0.0
        self.eff_cum_profits = 0.0
        self.N_trades = 0
        self.max_trades = max_trades
        self.strategy = strategy
        self.stop_date = stop_trade_date
        self.Total_stop_loss = Total_stop_loss
        self.stop_loss_pct = stop_loss_pct
        self.Total_Take_Profit = Total_Take_Profit
        self.K = 0
        self.K_Threshold = 150
        self.Rep_Trade = pd.DataFrame()
        self.Position_Long = Position_Long
        self.Position_Neutral = Position_Neutral
        self.Position_Short = Position_Short
        self.parameters = parameters
        self.order = None
        self.stop_order_id = None
        self.stop_loss_price = None
        self.current_price = None
        self.filled_units = self.units
        self.use_testnet = use_testnet
        self._stream_stop_event = threading.Event()

        # Vol regime filter
        self._vol_regime_window = int(vol_regime_window)
        self._vol_regime_multiplier = float(vol_regime_multiplier)

        # Performance monitor
        self._perf_monitor_trades       = int(perf_monitor_trades)
        self._perf_monitor_min_win_rate = float(perf_monitor_min_win_rate)
        self._trade_profits: list       = []   # net profit of each completed trade
        self._perf_halted               = False

        # No-trade monitor
        self._no_trade_warn_bars  = int(perf_monitor_no_trade_bars)
        self._bars_since_trade    = 0
        self._no_trade_warned     = False
        _bar_mins = {"1m":1,"3m":3,"5m":5,"15m":15,"30m":30,
                     "1h":60,"2h":120,"4h":240,"6h":360,"8h":480,"12h":720}
        self._bar_minutes = _bar_mins.get(str(bar_length), 5)

        # Adaptive re-selection
        self._opt_settings        = opt_settings or {}
        self._strategy_update_file = os.path.join("Optimize", "strategy_update.json")
        self._strategy_loaded_at  = datetime.utcnow()
        self._awaiting_reselect   = False   # True = pause new entries until update applied
        self._selector_thread     = None    # type: threading.Thread | None
        _reselect_hours = float(adaptive_reselect_hours) if adaptive_reselect_hours else 0.0
        self._reselect_every_bars = (
            max(1, int(_reselect_hours * 60 / self._bar_minutes))
            if _reselect_hours > 0 else 0   # 0 = time-based schedule disabled
        )
        self._bars_since_reselect = 0

        # Conv1D signal filter
        self._conv1d_mode       = str(conv1d_mode).lower()   # "off" | "filter" | "pure"
        self._conv1d_confidence = float(conv1d_confidence)
        self._conv1d_time_step  = int(conv1d_time_step)
        self._conv1d_model      = None   # loaded lazily on first use
        self._conv1d_scaler     = None
        self._conv1d_feat_cols  = None

        # Daily P&L tracking (resets at midnight UTC)
        self._daily_pnl = 0.0
        self._daily_trades = 0
        self._today = date.today()
        self._daily_halted = False

        # Risk management — thresholds computed from start balance
        self._start_balance = self._get_usdt_balance()
        self._daily_loss_limit = (
            self._start_balance * max_daily_loss_pct if max_daily_loss_pct > 0 else 0.0
        )
        self._total_drawdown_limit = (
            self._start_balance * max_total_drawdown if max_total_drawdown > 0 else 0.0
        )
        self._peak_cum_profits = 0.0

        logger.info(
            f"FuturesTrader initialized: broker={self.broker_name}, symbol={self.symbol}, "
            f"leverage={self.leverage}, strategy={self.strategy}, "
            f"vol_regime_window={self._vol_regime_window}"
        )
        logger.info(
            f"Risk limits — start_balance={self._start_balance:.2f} USDT | "
            f"daily_loss_limit={self._daily_loss_limit:.2f} USDT | "
            f"total_drawdown_limit={self._total_drawdown_limit:.2f} USDT"
        )

    # ------------------------------------------------------------------ #
    #  Balance helper                                                      #
    # ------------------------------------------------------------------ #

    def _get_usdt_balance(self) -> float:
        """Return available USDT balance in the futures account."""
        try:
            return self.broker.get_balance("USDT")
        except Exception as e:
            logger.warning(f"Could not fetch USDT balance: {e}")
            return 0.0

    # ------------------------------------------------------------------ #
    #  Startup                                                             #
    # ------------------------------------------------------------------ #

    def start_trading(self, historical_days):
        self.broker.set_leverage(self.symbol, self.leverage)
        self._reconcile_position()

        Telegram_Alerts.send_alert(
            f"🚀 <b>Trading started</b>\n"
            f"Broker: {self.broker_name}\n"
            f"Symbol: {self.symbol} | {self.bar_length}\n"
            f"Strategy: {self.strategy}\n"
            f"Testnet: {self.use_testnet}\n"
            f"Balance: {self._start_balance:.2f} USDT | "
            f"Daily limit: {self._daily_loss_limit:.2f} | "
            f"Drawdown limit: {self._total_drawdown_limit:.2f}"
        )

        if self.bar_length in self.available_intervals:
            self.get_most_recent(symbol=self.symbol, interval=self.bar_length,
                                 days=historical_days)
            try:
                self.broker.stream_candles(self.symbol, self.bar_length,
                                           self._on_candle_close,
                                           stop_event=self._stream_stop_event)
            except KeyboardInterrupt:
                logger.info("KeyboardInterrupt received — shutting down gracefully.")
                self._graceful_shutdown()

    # ------------------------------------------------------------------ #
    #  State persistence                                                   #
    # ------------------------------------------------------------------ #

    def _save_state(self):
        state = {
            "symbol": self.symbol,
            "strategy": self.strategy,
            "position": self.position,
            "units": self.units,
            "filled_units": self.filled_units,
            "cum_profits": self.cum_profits,
            "N_trades": self.N_trades,
            "stop_loss_price": self.stop_loss_price,
            "stop_order_id": self.stop_order_id,
            "timestamp": datetime.utcnow().isoformat(),
        }
        try:
            with open(_STATE_FILE, "w") as f:
                json.dump(state, f, indent=2)
            logger.debug(f"State saved: position={self.position}, units={self.units}")
        except Exception as e:
            logger.warning(f"Could not save state file: {e}")

    def _load_state(self):
        if not os.path.exists(_STATE_FILE):
            return False
        try:
            with open(_STATE_FILE, "r") as f:
                state = json.load(f)
            if state.get("symbol") != self.symbol or state.get("strategy") != self.strategy:
                logger.warning(
                    f"State file mismatch (saved: {state.get('symbol')}/{state.get('strategy')}, "
                    f"current: {self.symbol}/{self.strategy}) — ignoring."
                )
                return False
            self.position     = state.get("position", 0)
            self.units        = state.get("units", self.units)
            self.filled_units = state.get("filled_units", self.units)
            self.cum_profits  = state.get("cum_profits", 0)
            self.N_trades     = state.get("N_trades", 0)
            self.stop_loss_price = state.get("stop_loss_price")
            self.stop_order_id   = state.get("stop_order_id")
            logger.info(
                f"State restored: position={self.position}, units={self.units}, "
                f"trades={self.N_trades}, saved_at={state.get('timestamp')}"
            )
            return True
        except Exception as e:
            logger.warning(f"Failed to load state file: {e}")
            return False

    def _clear_state(self):
        try:
            if os.path.exists(_STATE_FILE):
                os.remove(_STATE_FILE)
                logger.debug("State file cleared.")
        except Exception as e:
            logger.warning(f"Could not remove state file: {e}")

    # ------------------------------------------------------------------ #
    #  Trade journal                                                       #
    # ------------------------------------------------------------------ #

    def _append_trade_journal(self, action, price, units, profit):
        row = {
            "timestamp_utc":   datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol":          self.symbol,
            "bar_length":      self.bar_length,
            "strategy":        self.strategy,
            "action":          action,
            "price":           price,
            "units":           units,
            "profit":          profit,
            "cum_profit":      self.cum_profits,
            "stop_loss_price": self.stop_loss_price,
        }
        write_header = not os.path.exists(_JOURNAL_FILE)
        try:
            with open(_JOURNAL_FILE, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=_JOURNAL_COLUMNS)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
        except Exception as e:
            logger.warning(f"Trade journal write failed: {e}")

    # ------------------------------------------------------------------ #
    #  Volatility regime filter                                            #
    # ------------------------------------------------------------------ #

    def _is_regime_ok(self) -> bool:
        """Mirror of BackTestingBase.run_backtest() vol_regime logic."""
        if self._vol_regime_window == 0:
            return True
        close = self.data["Close"]
        if len(close) < self._vol_regime_window + 1:
            return True
        returns = np.log(close / close.shift(1)).dropna()
        baseline_vol = returns.expanding(min_periods=self._vol_regime_window).std()
        rolling_vol  = returns.rolling(
            self._vol_regime_window, min_periods=self._vol_regime_window // 2
        ).std()
        regime_ok = (
            rolling_vol <= self._vol_regime_multiplier * baseline_vol
        ).shift(1).fillna(True)
        return bool(regime_ok.iloc[-1])

    # ------------------------------------------------------------------ #
    #  Risk management checks                                              #
    # ------------------------------------------------------------------ #

    def _check_daily_loss_limit(self) -> bool:
        """Return True if trading is allowed today, False if limit is breached."""
        if self._daily_loss_limit <= 0:
            return True
        if self._daily_pnl < -self._daily_loss_limit:
            if not self._daily_halted:
                msg = (
                    f"Daily loss limit hit: {self._daily_pnl:.2f} USDT "
                    f"(limit: -{self._daily_loss_limit:.2f} USDT) — "
                    f"pausing trades until midnight UTC."
                )
                logger.warning(msg)
                Telegram_Alerts.send_alert(f"🛑 <b>Daily Loss Limit</b>\n{msg}")
                self._daily_halted = True
            return False
        return True

    def _check_circuit_breaker(self):
        """Halt the bot permanently if cumulative drawdown exceeds limit."""
        if self._total_drawdown_limit <= 0:
            return
        self._peak_cum_profits = max(self._peak_cum_profits, self.cum_profits)
        drawdown = self._peak_cum_profits - self.cum_profits
        if drawdown > self._total_drawdown_limit:
            msg = (
                f"Circuit breaker triggered: drawdown {drawdown:.2f} USDT "
                f"> limit {self._total_drawdown_limit:.2f} USDT. "
                f"Halting all trading — manual restart required."
            )
            logger.error(msg)
            Telegram_Alerts.send_alert(f"🚨 <b>CIRCUIT BREAKER</b>\n{msg}")
            self._halt_trading()

    def _halt_trading(self):
        """Close open position and stop the bot. Requires manual restart."""
        logger.error("Halting trading.")
        if self.position == 1:
            try:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="SELL", order_type="MARKET",
                    quantity=self.filled_units,
                )
                self._confirm_fill(self.order)
                self.report_trade("CIRCUIT BREAKER — CLOSING LONG")
                self.position = 0
            except Exception as e:
                logger.error(f"Failed to close long on circuit breaker: {e}")
        elif self.position == -1:
            try:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="BUY", order_type="MARKET",
                    quantity=self.filled_units,
                )
                self._confirm_fill(self.order)
                self.report_trade("CIRCUIT BREAKER — CLOSING SHORT")
                self.position = 0
            except Exception as e:
                logger.error(f"Failed to close short on circuit breaker: {e}")
        self._clear_state()
        self._stream_stop_event.set()
        self.broker.stop_stream()

    # ------------------------------------------------------------------ #
    #  Order lifecycle helpers                                             #
    # ------------------------------------------------------------------ #

    def _reconcile_position(self):
        self._load_state()
        try:
            position = self.broker.get_position(self.symbol)
            if position is not None:
                live_side = position["side"]
                if live_side != self.position:
                    logger.warning(
                        f"State file says position={self.position} but exchange "
                        f"has size={position['size']} (side={live_side}). Trusting exchange."
                    )
                self.position = live_side
                self.units = position["size"]
                self.filled_units = self.units
                logger.info(
                    f"Reconciled with exchange: side={self.position}, units={self.units}"
                )
                return
            self.position = 0
            logger.info("Reconciled with exchange: no open position — starting neutral.")
        except Exception as e:
            logger.warning(
                f"Position reconciliation failed: {e}. "
                f"Proceeding with position={self.position}"
            )

    def _api_call_with_retry(self, func, *args, max_retries=3, **kwargs):
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except InsufficientMarginError as e:
                msg = f"Insufficient margin — order aborted: {e}"
                logger.error(msg)
                Telegram_Alerts.send_alert(f"⚠️ <b>Margin Error</b>\n{msg}")
                raise
            except RateLimitError as e:
                logger.warning(f"Rate limited (attempt {attempt + 1}). Waiting 60s... ({e})")
                time.sleep(60)
                continue
            except BrokerAPIError as e:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                logger.warning(
                    f"{self.broker_name} API error (attempt {attempt + 1}/{max_retries}): "
                    f"{e}. Retrying in {wait}s..."
                )
                time.sleep(wait)
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                logger.warning(
                    f"API call failed (attempt {attempt + 1}/{max_retries}): {e}. "
                    f"Retrying in {wait}s..."
                )
                time.sleep(wait)

    def _confirm_fill(self, order, max_retries=5):
        order_id = order["order_id"]
        for _ in range(max_retries):
            status = self._api_call_with_retry(
                self.broker.get_order,
                symbol=self.symbol, order_id=order_id,
            )
            if status["status"] == "FILLED":
                filled_qty = float(status.get("filled_qty", 0))
                self.filled_units = filled_qty if filled_qty > 0 else self.units
                return status
            time.sleep(0.5)
        logger.warning(f"Order {order_id} not confirmed filled after {max_retries} polls.")
        return None

    def _cancel_stop_order(self):
        if self.stop_order_id is None:
            return
        try:
            self._api_call_with_retry(
                self.broker.cancel_order,
                symbol=self.symbol, order_id=self.stop_order_id,
            )
        except Exception as e:
            logger.warning(f"Could not cancel stop order {self.stop_order_id}: {e}")
        self.stop_order_id = None
        self.stop_loss_price = None

    def _place_stop_order(self, stop_price, close_side):
        self._cancel_stop_order()
        try:
            stop_order = self._api_call_with_retry(
                self.broker.create_order,
                symbol=self.symbol, side=close_side, order_type="STOP_MARKET",
                quantity=None, stop_price=stop_price, reduce_only=True,
            )
            self.stop_order_id = stop_order["order_id"]
            self.stop_loss_price = stop_price
            logger.info(f"Stop order placed: id={self.stop_order_id}, stopPrice={stop_price}")
        except Exception as e:
            logger.warning(f"Failed to place STOP_MARKET at {stop_price}: {e}")
            self.stop_order_id = None

    def _check_stop_hit(self):
        if self.stop_order_id is None:
            return
        try:
            status = self._api_call_with_retry(
                self.broker.get_order,
                symbol=self.symbol, order_id=self.stop_order_id,
            )
            if status["status"] == "FILLED":
                self.order = status
                self.report_trade("STOP LOSS HIT (exchange-native STOP_MARKET)")
                self.position = 0
                self._save_state()
                self.stop_order_id = None
                self.stop_loss_price = None
        except Exception as e:
            logger.warning(f"Could not check stop order status: {e}")

    def _graceful_shutdown(self):
        logger.info(f"Graceful shutdown: current position={self.position}")
        if self.position == 1:
            try:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="SELL", order_type="MARKET",
                    quantity=self.filled_units,
                )
                self._confirm_fill(self.order)
                self.report_trade("GRACEFUL SHUTDOWN — CLOSING LONG")
                self.position = 0
            except Exception as e:
                logger.error(f"Failed to close long on shutdown: {e}")
        elif self.position == -1:
            try:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="BUY", order_type="MARKET",
                    quantity=self.filled_units,
                )
                self._confirm_fill(self.order)
                self.report_trade("GRACEFUL SHUTDOWN — CLOSING SHORT")
                self.position = 0
            except Exception as e:
                logger.error(f"Failed to close short on shutdown: {e}")
        self._send_session_summary()
        self._clear_state()
        self._stream_stop_event.set()
        self.broker.stop_stream()
        logger.info("Shutdown complete.")

    # ------------------------------------------------------------------ #
    #  Performance monitor                                                 #
    # ------------------------------------------------------------------ #

    def _check_performance_monitor(self):
        """Called after every trade. Every perf_monitor_trades trades, evaluates
        rolling win rate and Sharpe. Halts if either breaches threshold."""
        if self._perf_halted:
            return
        n = self._perf_monitor_trades
        if self.N_trades % n != 0:
            return

        profits = self._trade_profits[-n:]
        if len(profits) < n:
            return

        wins      = sum(1 for p in profits if p > 0)
        win_rate  = wins / n
        mean_p    = float(np.mean(profits))
        std_p     = float(np.std(profits))
        roll_sharpe = (mean_p / std_p) if std_p > 0 else (1.0 if mean_p >= 0 else -1.0)

        elapsed_hrs = round(self.N_trades * self._bar_minutes / 60, 1)

        # Always send a status ping every N trades
        status_emoji = "✅" if win_rate >= self._perf_monitor_min_win_rate and roll_sharpe >= 0 else "⚠️"
        Telegram_Alerts.send_alert(
            f"{status_emoji} <b>Performance Check — Trade #{self.N_trades}</b>\n"
            f"Last {n} trades | {elapsed_hrs}h running\n"
            f"Win rate  : {win_rate:.0%}  (threshold {self._perf_monitor_min_win_rate:.0%})\n"
            f"Roll Sharpe: {roll_sharpe:.2f}  (threshold 0.00)\n"
            f"Avg P&L   : {mean_p:.4f} USDT | Cum: {self.cum_profits:.4f} USDT"
        )
        logger.info(
            f"Perf monitor [{self.N_trades} trades]: win_rate={win_rate:.2%}, "
            f"roll_sharpe={roll_sharpe:.3f}, avg_pnl={mean_p:.4f}"
        )

        # Hard gates — only halt if we have at least 2×N trades so early noise doesn't trigger
        if self.N_trades < 2 * n:
            return

        halt_reasons = []
        if win_rate < self._perf_monitor_min_win_rate:
            halt_reasons.append(f"win rate {win_rate:.0%} < {self._perf_monitor_min_win_rate:.0%}")
        if roll_sharpe < 0:
            halt_reasons.append(f"rolling Sharpe {roll_sharpe:.2f} < 0")

        if halt_reasons:
            reason_str = " | ".join(halt_reasons)
            self._perf_halted       = True
            self._awaiting_reselect = True   # pause new entries while selector runs
            logger.warning(f"Performance degradation — triggering background re-selection: {reason_str}")
            Telegram_Alerts.send_alert(
                f"⚠️ <b>Strategy Degradation Detected</b>\n"
                f"Symbol: {self.symbol} | Strategy: {self.strategy}\n"
                f"After {self.N_trades} trades ({elapsed_hrs}h)\n"
                f"Reason: {reason_str}\n"
                f"Cumulative P&L: {self.cum_profits:.4f} USDT\n"
                f"→ Launching strategy re-selector in background.\n"
                f"→ New entries paused. Existing position and stop orders remain active."
            )
            self._launch_background_selector(triggered_by="degradation")

    def _check_no_trade_warning(self):
        """Called on every complete bar. Sends one Telegram warning if no
        trade has fired for perf_monitor_no_trade_bars consecutive bars."""
        if self._no_trade_warned:
            return
        self._bars_since_trade += 1
        if self._bars_since_trade < self._no_trade_warn_bars:
            return

        idle_mins = self._bars_since_trade * self._bar_minutes
        idle_hrs  = round(idle_mins / 60, 1)
        msg = (
            f"⏳ <b>No Trade Warning</b>\n"
            f"Symbol: {self.symbol} | Strategy: {self.strategy}\n"
            f"No trade for {self._bars_since_trade} bars ({idle_hrs}h)\n"
            f"Total trades so far: {self.N_trades}\n"
            f"Market may be ranging or strategy signal threshold not reached.\n"
            f"→ Consider checking regime filter or switching strategy."
        )
        logger.warning(
            f"No-trade warning: {self._bars_since_trade} bars "
            f"({idle_hrs}h) without a trade."
        )
        Telegram_Alerts.send_alert(msg)
        self._no_trade_warned = True  # send once per silence period

    # ------------------------------------------------------------------ #
    #  Conv1D direction filter                                             #
    # ------------------------------------------------------------------ #

    def _load_conv1d_model(self) -> bool:
        """Load the saved Conv1D model, scaler, and config. Called once on first use."""
        import json, pickle
        config_path = os.path.join("Configs", "conv1d_signal_model_config.json")
        if not os.path.exists(config_path):
            logger.warning("Conv1D config not found — disabling conv1d_mode.")
            self._conv1d_mode = "off"
            return False
        try:
            import tensorflow as tf
            with open(config_path, "r") as f:
                cfg = json.load(f)
            model_path  = cfg.get("model_path",  os.path.join("Configs", "conv1d_signal_model.keras"))
            scaler_path = cfg.get("scaler_path", os.path.join("Configs", "conv1d_signal_model_scaler.pkl"))
            if not os.path.exists(model_path):
                logger.warning(f"Conv1D model not found at {model_path} — disabling conv1d_mode.")
                self._conv1d_mode = "off"
                return False
            self._conv1d_model     = tf.keras.models.load_model(model_path)
            self._conv1d_feat_cols = cfg["feature_cols"]
            self._conv1d_time_step = cfg.get("time_step", self._conv1d_time_step)
            self._conv1d_confidence = cfg.get("confidence_threshold", self._conv1d_confidence)
            with open(scaler_path, "rb") as f:
                self._conv1d_scaler = pickle.load(f)
            logger.info(f"Conv1D signal model loaded from {model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load Conv1D model: {e}")
            self._conv1d_mode = "off"
            return False

    def _conv1d_predict(self) -> int:
        """Run Conv1D inference on the last time_step bars of self.data.
        Returns 1 (LONG), -1 (SHORT), or 0 (FLAT/uncertain)."""
        if self._conv1d_model is None:
            if not self._load_conv1d_model():
                return 0

        df = self.data.copy()
        if len(df) < self._conv1d_time_step + 30:
            return 0

        close = df["Close"].astype(float)
        high  = df["High"].astype(float)
        low   = df["Low"].astype(float)
        vol   = df["Volume"].astype(float)

        df["log_ret"] = np.log(close / close.shift(1))
        delta = close.diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        df["rsi14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        df["macd"]        = ema12 - ema26
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["macd_hist"]   = df["macd"] - df["macd_signal"]
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        df["bb_pct_b"]    = (close - (bb_mid - 2 * bb_std)) / (4 * bb_std).replace(0, np.nan)
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low  - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        df["atr14"]       = tr.rolling(14).mean() / close
        df["ema20_slope"] = close.ewm(span=20, adjust=False).mean().diff() / close
        df["vol_norm"]    = vol / vol.rolling(20).mean().replace(0, np.nan)

        feat_cols = self._conv1d_feat_cols
        df = df.dropna(subset=feat_cols)
        if len(df) < self._conv1d_time_step:
            return 0

        seq        = df[feat_cols].values[-self._conv1d_time_step:]
        seq_scaled = self._conv1d_scaler.transform(seq).reshape(1, self._conv1d_time_step, len(feat_cols))
        probs      = self._conv1d_model.predict(seq_scaled, verbose=0)[0]
        pred_cls   = int(np.argmax(probs))
        max_prob   = float(probs[pred_cls])

        if max_prob < self._conv1d_confidence:
            return 0
        if pred_cls == 2:
            return 1    # UP → LONG
        if pred_cls == 0:
            return -1   # DOWN → SHORT
        return 0        # FLAT

    # ------------------------------------------------------------------ #
    #  Adaptive strategy re-selection                                      #
    # ------------------------------------------------------------------ #

    def _launch_background_selector(self, triggered_by="scheduled"):
        """Spawn a daemon thread that runs the Strategy Selector and writes the
        result to Optimize/strategy_update.json.  The main trading thread is
        never blocked — it just checks the file on each complete bar."""
        if self._selector_thread is not None and self._selector_thread.is_alive():
            logger.info("Background selector already running — skipping launch.")
            return

        if not self._opt_settings:
            logger.warning("No opt_settings provided — cannot run background selector.")
            if triggered_by == "degradation":
                # No selector available: fall back to the old halt behaviour
                self._halt_trading()
            return

        pause_note = (
            "New entries paused until a better strategy is found."
            if self._awaiting_reselect
            else "Bot keeps trading while selector runs."
        )
        Telegram_Alerts.send_alert(
            f"🔄 <b>Strategy Re-selection Started</b> ({triggered_by})\n"
            f"Symbol: {self.symbol} | {self.bar_length}\n"
            f"{pause_note}"
        )
        logger.info(f"Launching background selector (triggered_by={triggered_by}).")

        # Capture locals so the thread closure is self-contained
        opt         = self._opt_settings
        broker_name = self.broker_name
        market_type = self.market_type
        symbol      = self.symbol
        bar_length  = self.bar_length
        tc          = opt.get("tc", -0.0005)
        leverage    = self.leverage
        out_file    = self._strategy_update_file

        def _run():
            try:
                import Strategy_Selector as _SS
                _SS.run_selector_to_file(
                    client=None,
                    symbol=symbol,
                    bar_length=bar_length,
                    tc=tc,
                    leverage=leverage,
                    output_file=out_file,
                    triggered_by=triggered_by,
                    selector_days=int(opt.get("selector_days", 90)),
                    candidate_strategies=opt.get("candidate_strategies"),
                    opt_metric=opt.get("metric", "Robust"),
                    opt_n_splits=int(opt.get("n_splits", 4)),
                    opt_min_trades=int(opt.get("min_trades", 15)),
                    opt_min_win_rate=float(opt.get("min_win_rate", 0.40)),
                    opt_max_drawdown=float(opt.get("max_drawdown", -0.50)),
                    opt_warmup_bars=int(opt.get("warmup_bars", 150)),
                    opt_max_workers=opt.get("max_workers"),
                    opt_min_valid_folds=int(opt.get("min_valid_folds", 1)),
                    opt_win_rate_floor=float(opt.get("win_rate_floor", 0.20)),
                    opt_min_data_bars=int(opt.get("min_data_bars", 200)),
                    opt_sl_range=opt.get("sl_range"),
                    opt_tp_range=opt.get("tp_range"),
                    win_rate_penalty_mult=float(opt.get("win_rate_penalty_mult", 2.0)),
                    drawdown_penalty_mult=float(opt.get("drawdown_penalty_mult", 1.0)),
                    sharpe_penalty_mult=float(opt.get("sharpe_penalty_mult", 0.5)),
                    holdout_frac=float(opt.get("holdout_frac", 0.30)),
                    slippage_bps=float(opt.get("slippage_bps", 1.0)),
                    funding_rate_per8h=float(opt.get("funding_rate_per8h", 0.0001)),
                    vol_regime_window=int(opt.get("vol_regime_window", 0)),
                    vol_regime_multiplier=float(opt.get("vol_regime_multiplier", 2.0)),
                    broker=broker_name,
                    market_type=market_type,
                )
            except Exception as e:
                logger.error(f"Background selector thread crashed: {e}", exc_info=True)

        self._selector_thread = threading.Thread(
            target=_run, daemon=True, name="StrategySelector"
        )
        self._selector_thread.start()

    def _check_strategy_update(self):
        """Read strategy_update.json on each complete bar and apply if ready."""
        try:
            if not os.path.exists(self._strategy_update_file):
                return
            with open(self._strategy_update_file, "r") as f:
                data = json.load(f)
        except Exception:
            return

        if data.get("status") != "ready":
            return

        try:
            file_ts = datetime.fromisoformat(data["timestamp"])
        except Exception:
            return

        if file_ts <= self._strategy_loaded_at:
            return  # already applied or predates this session

        self._apply_strategy_update(data)

    def _apply_strategy_update(self, data):
        """Hot-swap strategy and parameters.  The open position is kept as-is;
        the new strategy's signals take effect on the very next bar."""
        new_strategy = data.get("strategy")
        new_params   = tuple(data.get("params", []))
        holdout_sr   = data.get("holdout_sharpe", float("nan"))
        triggered_by = data.get("triggered_by", "scheduled")

        if not new_strategy or not new_params:
            logger.warning("Strategy update file missing strategy/params — ignoring.")
            return

        old_strategy = self.strategy
        old_sl       = self.stop_loss_pct
        self.strategy            = new_strategy
        self.parameters          = new_params
        self._strategy_loaded_at = datetime.utcnow()
        self._awaiting_reselect  = False
        self._perf_halted        = False   # fresh start for the new strategy
        self._trade_profits      = []      # reset rolling performance window
        self._bars_since_reselect = 0

        # Apply optimized SL if within safe bounds (0.5% – 5%)
        sl_note = ""
        opt_sl = data.get("stop_loss_pct")
        if opt_sl is not None:
            opt_sl = float(opt_sl)
            if 0.005 <= opt_sl <= 0.05:
                self.stop_loss_pct = opt_sl
                if opt_sl != old_sl:
                    sl_note = f"\nSL updated: {old_sl:.1%} → {opt_sl:.1%}"
                    logger.info(f"Stop loss updated by selector: {old_sl:.1%} → {opt_sl:.1%}")
            else:
                logger.warning(
                    f"Optimized SL {opt_sl:.1%} outside safe range [0.5%–5%] — keeping {old_sl:.1%}"
                )

        self._save_state()

        # Mark file as applied so the same update is never re-applied on restart
        try:
            data["status"] = "applied"
            with open(self._strategy_update_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not mark strategy update as applied: {e}")

        sr_str = f"{holdout_sr:.3f}" if not np.isnan(holdout_sr) else "N/A"
        position_note = (
            "Open position kept — new strategy signals take over next bar."
            if self.position != 0 else "No open position — fresh start."
        )
        logger.info(
            f"Strategy swapped: {old_strategy} → {new_strategy}, "
            f"params={new_params}, sl={self.stop_loss_pct:.1%}, holdout_sharpe={sr_str}"
        )
        Telegram_Alerts.send_alert(
            f"♻️ <b>Strategy Updated</b> ({triggered_by})\n"
            f"{old_strategy} → {new_strategy}\n"
            f"Params: {new_params}\n"
            f"SL: {self.stop_loss_pct:.1%}{sl_note}\n"
            f"Holdout Sharpe: {sr_str}\n"
            f"{position_note}"
        )

    # ------------------------------------------------------------------ #
    #  Data ingestion                                                      #
    # ------------------------------------------------------------------ #

    def get_most_recent(self, symbol, interval, days):
        """Fetch recent history via the broker's own (already-proven) fetch
        path — same schema/DatetimeIndex used everywhere else in this
        codebase, so self.data lines up correctly with the live-tick updates
        _on_candle_close() makes below."""
        logger.info(f"Requesting live data ({days}) for {symbol} {interval}...")
        df = self.broker.fetch_historical_ohlcv(symbol, interval, start=days)
        logger.info(f"Total of {len(df)} candles collected.")
        logger.info(f"Live data range: {df.index.min()} → {df.index.max()}")
        self.data = df[["Open", "High", "Low", "Close", "Volume", "Complete"]].copy()
        self.prepared_data = self.data

    # ------------------------------------------------------------------ #
    #  Streaming                                                           #
    # ------------------------------------------------------------------ #

    def _on_candle_close(self, candle):
        """Called by self.broker.stream_candles() for every price update
        (Binance: every tick; ccxt: once per closed candle — see the
        streaming caveat in Dev_Log/roadmap.md Phase 7). candle is the
        normalized dict shape documented in Broker_Base.py.
        """
        start_time = pd.to_datetime(candle["open_time"], unit="ms")
        close_time = pd.to_datetime(candle["close_time"], unit="ms")
        first    = candle["open"]
        high     = candle["high"]
        low      = candle["low"]
        close    = candle["close"]
        volume   = candle["volume"]
        complete = candle["is_closed"]

        # Reset daily stats at midnight UTC
        today = date.today()
        if today != self._today:
            self._send_daily_summary()
            self._daily_pnl = 0.0
            self._daily_trades = 0
            self._daily_halted = False
            self._today = today
            logger.info("New trading day — daily stats reset.")

        # --- Session stop ---
        if close_time >= self.stop_date or self.N_trades >= self.max_trades:
            if self.position == 1:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="SELL", order_type="MARKET", quantity=self.units,
                )
                self._confirm_fill(self.order)
                self.report_trade(f"Stop Trading — GOING NEUTRAL, Quantity: {self.filled_units}")
                self.position = 0
                self._save_state()
            elif self.position == -1:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="BUY", order_type="MARKET", quantity=self.units,
                )
                self._confirm_fill(self.order)
                self.report_trade(f"Stop Trading — GOING NEUTRAL, Quantity: {self.filled_units}")
                self.position = 0
                self._save_state()
            else:
                logger.info("Session stop: no open position.")

            reason = "time limit" if close_time >= self.stop_date else "trade count limit"
            logger.info(f"Streaming halted: {reason} reached.")
            self._send_session_summary()
            self._clear_state()
            time.sleep(10)
            self._stream_stop_event.set()
            self.broker.stop_stream()
            return

        # --- Live candle update ---
        self.data.loc[start_time] = [first, high, low, close, volume, complete]
        data = self.data.copy()

        print(".", end="", flush=True)
        self.K += 1
        if self.K == self.K_Threshold:
            self.K = 0
            self.report_strategy()

        if complete:
            self._check_no_trade_warning()

            # Scheduled re-selection: fire every N bars (0 = disabled)
            if self._reselect_every_bars > 0:
                self._bars_since_reselect += 1
                if (self._bars_since_reselect >= self._reselect_every_bars
                        and not (self._selector_thread and self._selector_thread.is_alive())):
                    self._bars_since_reselect = 0
                    self._launch_background_selector(triggered_by="scheduled")

            # Hot-swap if selector finished with a new result
            self._check_strategy_update()

            # Daily loss limit gate — skip new trades, but SL/TP can still fire
            if not self._check_daily_loss_limit():
                return

            strategy_func = get_strategy_function(self.strategy)
            if strategy_func is None:
                logger.error(f"Unknown strategy '{self.strategy}' — skipping bar.")
                return
            try:
                if self.strategy in _NO_PARAM_STRATEGIES:
                    self.prepared_data = strategy_func(data)
                else:
                    self.prepared_data = strategy_func(data, self.parameters)

                # Vol regime filter — mirrors BackTestingBase.run_backtest()
                if not self._is_regime_ok():
                    logger.info(
                        "Vol regime filter: elevated volatility — signal suppressed."
                    )
                    self.prepared_data = self.prepared_data.copy()
                    self.prepared_data["position"] = 0

                self.execute_trades()

            except InsufficientMarginError:
                logger.error("Insufficient margin — trade skipped.")
            except BrokerAPIError as e:
                logger.error(f"{self.broker_name} API error: {e}")
            except Exception as e:
                logger.error(f"Unexpected error in execute_trades: {e}", exc_info=True)
                Telegram_Alerts.send_alert(f"🔴 <b>Error</b>\n{self.symbol} {self.strategy}\n{e}")

    # ------------------------------------------------------------------ #
    #  Trade execution                                                     #
    # ------------------------------------------------------------------ #

    def execute_trades(self):
        self._check_stop_hit()

        # While awaiting re-selection: don't open new positions when flat.
        # Existing positions are still managed by strategy signals and stop orders.
        if self._awaiting_reselect and self.position == 0:
            logger.debug("Awaiting strategy re-selection — skipping new entry.")
            return

        self.current_price = self.prepared_data["Close"].iloc[-1]
        stop_distance = self.current_price * self.stop_loss_pct
        signal = self.prepared_data["position"].iloc[-1]

        # Conv1D gate — only active when conv1d_mode != "off"
        if self._conv1d_mode != "off":
            conv1d_sig = self._conv1d_predict()
            if self._conv1d_mode == "filter":
                # Both rule-based AND Conv1D must agree; disagreement → FLAT
                if conv1d_sig != signal:
                    signal = 0
            elif self._conv1d_mode == "pure":
                # Conv1D drives all entries; rule-based strategy ignored
                signal = conv1d_sig

        # Long
        if self.Position_Long and signal == 1:
            new_stop = round(self.current_price - stop_distance, 5)
            if self.position == 0:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="BUY", order_type="MARKET", quantity=self.units,
                )
                self._confirm_fill(self.order)
                self.report_trade(f"GOING LONG, Quantity: {self.units}")
                self.position = 1
                self._save_state()
                self._place_stop_order(new_stop, "SELL")
            elif self.position == -1:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="BUY", order_type="MARKET", quantity=2 * self.units,
                )
                self._confirm_fill(self.order)
                self.report_trade(f"GOING LONG, Quantity: {self.units}")
                self.position = 1
                self._save_state()
                self._place_stop_order(new_stop, "SELL")

        # Neutral
        if self.Position_Neutral and signal == 0:
            if self.position == 1:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="SELL", order_type="MARKET", quantity=self.units,
                )
                self._confirm_fill(self.order)
                self.report_trade(f"GOING NEUTRAL, Quantity: {self.units}")
                self.position = 0
                self._save_state()
            elif self.position == -1:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="BUY", order_type="MARKET", quantity=self.units,
                )
                self._confirm_fill(self.order)
                self.report_trade(f"GOING NEUTRAL, Quantity: {self.units}")
                self.position = 0
                self._save_state()

        # Short
        if self.Position_Short and signal == -1:
            new_stop = round(self.current_price + stop_distance, 5)
            if self.position == 0:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="SELL", order_type="MARKET", quantity=self.units,
                )
                self._confirm_fill(self.order)
                self.report_trade(f"GOING SHORT, Quantity: {self.units}")
                self.position = -1
                self._save_state()
                self._place_stop_order(new_stop, "BUY")
            elif self.position == 1:
                self._cancel_stop_order()
                self.order = self._api_call_with_retry(
                    self.broker.create_order,
                    symbol=self.symbol, side="SELL", order_type="MARKET", quantity=2 * self.units,
                )
                self._confirm_fill(self.order)
                self.report_trade(f"GOING SHORT, Quantity: {self.units}")
                self.position = -1
                self._save_state()
                self._place_stop_order(new_stop, "BUY")

        # Take-profit PNL check
        if self.order is not None:
            pnl = self.report_pnl()
            if pnl > self.Total_Take_Profit:
                if self.position == 1:
                    self._cancel_stop_order()
                    self.order = self._api_call_with_retry(
                        self.broker.create_order,
                        symbol=self.symbol, side="SELL", order_type="MARKET", quantity=self.units,
                    )
                    self._confirm_fill(self.order)
                    self.report_trade("PNL TARGET HIT — CLOSING LONG POSITION")
                    self.position = 0
                    self._save_state()
                elif self.position == -1:
                    self._cancel_stop_order()
                    self.order = self._api_call_with_retry(
                        self.broker.create_order,
                        symbol=self.symbol, side="BUY", order_type="MARKET", quantity=self.units,
                    )
                    self._confirm_fill(self.order)
                    self.report_trade("PNL TARGET HIT — CLOSING SHORT POSITION")
                    self.position = 0
                    self._save_state()

    # ------------------------------------------------------------------ #
    #  Reporting                                                           #
    # ------------------------------------------------------------------ #

    def report_strategy(self):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        data = self.prepared_data
        filtered_data = data.drop(
            columns=["Open", "High", "Low", "Complete"], errors="ignore"
        )
        separator = "-" * 50
        lines = [
            "", separator,
            f"| {'Strategy Report'.center(46)} |", separator,
            f"| Trade Number        : {self.N_trades:<24} |",
            f"| Time                : {now:<24} |",
            separator,
        ]
        for col in filtered_data.columns:
            v = filtered_data[col].iloc[-1]
            fmt = f"{v:.5f}" if isinstance(v, float) else str(v)
            lines.append(f"| {col:<20}: {fmt:<24} |")
        lines.append(separator)
        logger.info("\n".join(lines))

    def report_trade(self, going):
        order = self.order
        separator1 = "%" * 100

        data = self.prepared_data
        filtered_data = data.drop(
            columns=["Open", "High", "Low", "Complete"], errors="ignore"
        )

        self.N_trades += 1
        time.sleep(0.1)
        order_time = order["update_time"]
        trades = self.broker.get_account_trades(self.symbol, order_time)
        order_time_str = pd.to_datetime(order_time, unit="ms").strftime('%Y-%m-%d %H:%M')

        df = pd.DataFrame(trades)
        for col in ["qty", "quote_qty", "commission", "realized_pnl"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        base_units  = round(df.qty.sum(), 5)
        quote_units = round(df.quote_qty.sum(), 5)
        commission  = -round(df.commission.sum(), 5)
        real_profit = round(df.realized_pnl.sum(), 5)
        price = round(quote_units / base_units, 5) if base_units else 0.0

        self.filled_units = base_units
        net_profit = round(commission + real_profit, 5)
        self.cum_profits += net_profit
        self._daily_pnl += net_profit
        self._daily_trades += 1
        self.Rep_Trade = pd.concat([self.Rep_Trade, df], ignore_index=True)

        # Track profit for performance monitor
        self._trade_profits.append(net_profit)

        # Reset no-trade counter — a trade just fired
        self._bars_since_trade = 0
        self._no_trade_warned  = False

        # Trade journal
        self._append_trade_journal(going, price, base_units, net_profit)

        # Circuit breaker check (after cum_profits updated)
        self._check_circuit_breaker()

        # Telegram alert
        emoji = "🟢" if net_profit >= 0 else "🔴"
        Telegram_Alerts.send_alert(
            f"{emoji} <b>Trade #{self.N_trades}</b>\n"
            f"{going}\n"
            f"Price: {price} | Units: {base_units}\n"
            f"Profit: {net_profit:.4f} USDT\n"
            f"Cumulative: {self.cum_profits:.4f} USDT"
        )

        # Performance monitor (runs every perf_monitor_trades trades)
        self._check_performance_monitor()

        separator = "-" * 81
        file_path = "trade_report.txt"

        def log_and_save(text):
            print(text)
            with open(file_path, "a") as f:
                f.write(text + "\n")

        log_and_save(separator1)
        log_and_save(separator)
        log_and_save(f"| Trade Number          : {self.N_trades:<53} |")
        log_and_save(f"| Date                  : {order_time_str:<53} |")
        log_and_save(separator)
        log_and_save(f"| {'Strategy Report'.center(77)} |")
        log_and_save(separator)
        for col in filtered_data.columns:
            v = filtered_data[col].iloc[-1]
            fmt = f"{v:.5f}" if isinstance(v, float) else str(v)
            log_and_save(f"| {col:<22}: {fmt:<53} |")
        log_and_save(separator)
        log_and_save(f"| {'Trade Report'.center(77)} |")
        log_and_save(separator)
        log_and_save(f"| Action                : {going:<53} |")
        log_and_save(f"| Base Units            : {base_units:<53} |")
        log_and_save(f"| Quote Units           : {quote_units:<53} |")
        log_and_save(f"| Price                 : {price:<53} |")
        log_and_save(f"| Stop Loss Set         : {str(self.stop_loss_price):<53} |")
        log_and_save(f"| Profit                : {real_profit:<53} |")
        log_and_save(f"| Cumulative Profit     : {self.cum_profits:<53} |")
        log_and_save(separator)
        log_and_save(separator1)

        logger.info(
            f"Trade #{self.N_trades}: {going} | price={price} | "
            f"profit={net_profit} | cum={self.cum_profits}"
        )

    def report_pnl(self):
        order_time = self.order["update_time"]
        trades = self.broker.get_account_trades(self.symbol, order_time)
        df = pd.DataFrame(trades, columns=["commission", "realized_pnl"]).apply(
            pd.to_numeric, errors="coerce"
        )
        return round(df["realized_pnl"].sum(), 5) - round(df["commission"].sum(), 5)

    def _send_daily_summary(self):
        msg = (
            f"📊 <b>Daily Summary</b> — {self._today}\n"
            f"Symbol: {self.symbol} | Strategy: {self.strategy}\n"
            f"Trades: {self._daily_trades} | Daily P&L: {self._daily_pnl:.4f} USDT\n"
            f"Cumulative P&L: {self.cum_profits:.4f} USDT"
        )
        logger.info(
            f"Daily summary: trades={self._daily_trades}, "
            f"daily_pnl={self._daily_pnl:.4f}, cum={self.cum_profits:.4f}"
        )
        Telegram_Alerts.send_alert(msg)

    def _send_session_summary(self):
        msg = (
            f"🏁 <b>Session Ended</b>\n"
            f"Symbol: {self.symbol} | Strategy: {self.strategy}\n"
            f"Total trades: {self.N_trades}\n"
            f"Cumulative P&L: {self.cum_profits:.4f} USDT"
        )
        logger.info(
            f"Session ended: total_trades={self.N_trades}, cum_profit={self.cum_profits:.4f}"
        )
        Telegram_Alerts.send_alert(msg)
