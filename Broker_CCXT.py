# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""ccxt-backed BrokerClient for MEXC, Kraken, Coinbase, OKX, Bybit, KuCoin.

Binance is NOT routed through here — it keeps its existing python-binance
implementation (Trader.py / Main_Binance.py / Loading_Data.py)
unchanged. See Dev_Log/roadmap.md Phase 7 for the phased rollout plan and
the reasoning behind each design choice referenced in comments below.

This module is imported by Trader.py (Phase 7.2) for live/paper trading on
the 6 ccxt-backed brokers, alongside Broker_Binance.py for Binance. It is
still safe to exercise the public-data methods (fetch_historical_ohlcv,
get_ticker_price) without any API keys or risk to the running Binance
paper-trading session — only create_order/cancel_order/get_order/
get_position/get_account_trades need authenticated credentials.
"""

import logging
import threading
import time

import ccxt
import pandas as pd

from Broker_Base import (
    BrokerAPIError, BrokerClient, InsufficientMarginError, RateLimitError,
    klines_to_dataframe,
)

logger = logging.getLogger(__name__)

# Public-facing broker name (as used in Config_<BROKER>.txt / Main.py's
# Broker dispatch variable) -> ccxt exchange id for spot markets.
_SPOT_EXCHANGE_IDS = {
    "MEXC": "mexc",
    "Kraken": "kraken",
    "Coinbase": "coinbase",
    "OKX": "okx",
    "Bybit": "bybit",
    "KuCoin": "kucoin",
}

# Brokers whose futures/perpetual market uses a different ccxt exchange id
# than their spot market (most exchanges use one id + defaultType option;
# KuCoin is the exception — it ships a dedicated ccxt class for futures).
_FUTURES_EXCHANGE_ID_OVERRIDES = {
    "KuCoin": "kucoinfutures",
}

# Brokers with no futures/perpetual support in this bot (see roadmap decision).
_SPOT_ONLY_BROKERS = {"Kraken", "Coinbase"}

_KNOWN_QUOTE_CURRENCIES = ["USDT", "USDC", "USD", "BUSD", "EUR", "GBP", "BTC", "ETH"]


class CcxtBrokerClient(BrokerClient):
    def __init__(self, broker, market_type="future", api_key=None, api_secret=None,
                 sandbox=False, extra_params=None):
        """broker: one of the keys in _SPOT_EXCHANGE_IDS (e.g. "OKX").
        market_type: "spot" or "future". "future" is rejected for brokers in
        _SPOT_ONLY_BROKERS with a clear error rather than silently falling
        back to spot.
        """
        if broker not in _SPOT_EXCHANGE_IDS:
            raise ValueError(
                f"Unknown broker '{broker}'. Known: {sorted(_SPOT_EXCHANGE_IDS)}"
            )
        if market_type not in ("spot", "future"):
            raise ValueError("market_type must be 'spot' or 'future'")
        if market_type == "future" and broker in _SPOT_ONLY_BROKERS:
            raise ValueError(
                f"{broker} is spot-only in this bot (no futures/perpetual support). "
                f"Set market_type='spot' in the broker's Config_{broker}.txt."
            )

        self.broker = broker
        self.market_type = market_type

        if market_type == "future":
            exchange_id = _FUTURES_EXCHANGE_ID_OVERRIDES.get(broker, _SPOT_EXCHANGE_IDS[broker])
        else:
            exchange_id = _SPOT_EXCHANGE_IDS[broker]

        exchange_class = getattr(ccxt, exchange_id)
        config = {"enableRateLimit": True}
        if api_key and api_secret:
            config["apiKey"] = api_key
            config["secret"] = api_secret
        if market_type == "future" and broker not in _FUTURES_EXCHANGE_ID_OVERRIDES:
            # Exchanges that use one ccxt class for both spot and futures
            # (OKX, Bybit, MEXC) select the market via defaultType.
            config["options"] = {"defaultType": "swap"}

        self.exchange = exchange_class(config)
        if sandbox:
            self.exchange.set_sandbox_mode(True)

        self.exchange.load_markets()

    # ------------------------------------------------------------------
    # Symbols / capabilities
    # ------------------------------------------------------------------

    def supports_futures(self):
        return self.broker not in _SPOT_ONLY_BROKERS

    def normalize_symbol(self, symbol):
        if "/" in symbol:
            unified = symbol
        else:
            unified = None
            for quote in _KNOWN_QUOTE_CURRENCIES:
                if symbol.endswith(quote) and len(symbol) > len(quote):
                    base = symbol[: -len(quote)]
                    unified = f"{base}/{quote}"
                    break
            if unified is None:
                raise ValueError(
                    f"Cannot split '{symbol}' into base/quote — pass it as "
                    f"'BASE/QUOTE' explicitly."
                )

        if self.market_type == "future" and self.broker not in _FUTURES_EXCHANGE_ID_OVERRIDES:
            # ccxt unified swap symbols append ':SETTLE', e.g. BTC/USDT:USDT.
            if ":" not in unified:
                quote = unified.split("/")[1]
                unified = f"{unified}:{quote}"
        return unified

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    def get_balance(self, quote_currency="USDT"):
        balance = self.exchange.fetch_balance()
        free = balance.get(quote_currency, {}).get("free")
        if free is None:
            raise ValueError(
                f"No '{quote_currency}' balance entry returned by {self.broker}. "
                f"Available: {list(balance.get('free', {}).keys())}"
            )
        return float(free)

    def get_ticker_price(self, symbol):
        ticker = self.exchange.fetch_ticker(self.normalize_symbol(symbol))
        return float(ticker["last"])

    def set_leverage(self, symbol, leverage):
        if not self.supports_futures():
            logger.warning(f"{self.broker} is spot-only — ignoring set_leverage({leverage}).")
            return
        self.exchange.set_leverage(leverage, self.normalize_symbol(symbol))

    # ------------------------------------------------------------------
    # Historical data
    # ------------------------------------------------------------------

    def fetch_historical_ohlcv(self, symbol, bar_length, start, end=None):
        unified_symbol = self.normalize_symbol(symbol)
        if bar_length not in self.exchange.timeframes:
            raise ValueError(
                f"{self.broker} does not support timeframe '{bar_length}'. "
                f"Supported: {sorted(self.exchange.timeframes)}"
            )

        since_ms = int(pd_to_ms(start))
        end_ms = int(pd_to_ms(end)) if end else None

        all_rows = []
        previous_count = 0
        while True:
            batch = self.exchange.fetch_ohlcv(unified_symbol, timeframe=bar_length,
                                               since=since_ms, limit=1000)
            if not batch:
                break
            if end_ms:
                batch = [row for row in batch if row[0] <= end_ms]
            all_rows.extend(batch)
            if not batch:
                break
            since_ms = batch[-1][0] + 1
            if len(all_rows) == previous_count + 1 or (end_ms and batch[-1][0] >= end_ms):
                break
            previous_count = len(all_rows)
            time.sleep(self.exchange.rateLimit / 1000)

        return klines_to_dataframe(all_rows)

    # ------------------------------------------------------------------
    # Streaming (REST-polling candle close — see roadmap "streaming caveat")
    # ------------------------------------------------------------------

    def stream_candles(self, symbol, bar_length, on_candle_close, stop_event=None):
        unified_symbol = self.normalize_symbol(symbol)
        self._stream_stop_event = stop_event or threading.Event()
        stop_event = self._stream_stop_event
        poll_seconds = max(5, self.exchange.parse_timeframe(bar_length) // 6)
        last_closed_open_time = None

        while not stop_event.is_set():
            try:
                batch = self.exchange.fetch_ohlcv(unified_symbol, timeframe=bar_length, limit=2)
            except Exception as exc:
                logger.warning(f"{self.broker} stream_candles poll failed: {exc}")
                stop_event.wait(poll_seconds)
                continue

            if len(batch) >= 2:
                closed = batch[-2]
                open_time = closed[0]
                if open_time != last_closed_open_time:
                    last_closed_open_time = open_time
                    on_candle_close({
                        "symbol": symbol,
                        "bar_length": bar_length,
                        "open_time": open_time,
                        "close_time": batch[-1][0],
                        "open": closed[1],
                        "high": closed[2],
                        "low": closed[3],
                        "close": closed[4],
                        "volume": closed[5],
                        "is_closed": True,
                    })
            stop_event.wait(poll_seconds)

    # ------------------------------------------------------------------
    # Orders — see Broker_Base.py module docstring for the normalized
    # order/position/trade dict schemas every method here returns.
    #
    # CAVEAT (flagged, not yet resolved — see Dev_Log/roadmap.md Phase 7.3):
    # stop-order params (stopPrice vs stopLossPrice), position-side/hedge-
    # mode requirements, and the exact fields inside a trade's `info` blob
    # all vary per exchange. This implementation uses ccxt's most common
    # unified conventions as a best effort; each broker needs its own
    # sandbox smoke test (place + cancel a minimum-size order) before it is
    # trusted for real trading — same requirement already called out for
    # backtesting-only usage in Phase 7.1.
    # ------------------------------------------------------------------

    def create_order(self, symbol, side, order_type, quantity=None,
                      price=None, stop_price=None, reduce_only=False):
        unified_symbol = self.normalize_symbol(symbol)

        if quantity is None:
            if not reduce_only:
                raise ValueError(
                    f"{self.broker}: quantity is required unless reduce_only=True "
                    f"(close-whole-position)."
                )
            position = self.get_position(symbol)
            if position is None:
                raise BrokerAPIError(
                    f"{self.broker}: cannot close position on {symbol} — no open position found."
                )
            quantity = position["size"]

        params = {}
        if reduce_only:
            params["reduceOnly"] = True
        if stop_price is not None:
            # Both keys set: different exchanges key their stop price off
            # different unified param names in ccxt.
            params["stopPrice"] = stop_price
            params["stopLossPrice"] = stop_price

        raw = self._call(
            self.exchange.create_order, unified_symbol, order_type, side, quantity, price, params
        )
        return self._normalize_order(raw)

    def cancel_order(self, symbol, order_id):
        return self._call(self.exchange.cancel_order, order_id, self.normalize_symbol(symbol))

    def get_order(self, symbol, order_id):
        raw = self._call(self.exchange.fetch_order, order_id, self.normalize_symbol(symbol))
        return self._normalize_order(raw)

    def get_position(self, symbol):
        if not self.supports_futures():
            return None
        unified_symbol = self.normalize_symbol(symbol)
        positions = self._call(self.exchange.fetch_positions, [unified_symbol])
        for position in positions:
            if position.get("symbol") == unified_symbol and float(position.get("contracts") or 0) != 0:
                return self._normalize_position(position)
        return None

    def get_account_trades(self, symbol, start_time):
        raw_trades = self._call(
            self.exchange.fetch_my_trades, self.normalize_symbol(symbol), since=int(start_time)
        )
        return [self._normalize_trade(t) for t in raw_trades]

    # ------------------------------------------------------------------
    # Exception translation + response normalization
    # ------------------------------------------------------------------

    def _call(self, func, *args, **kwargs):
        try:
            return func(*args, **kwargs)
        except ccxt.InsufficientFunds as e:
            raise InsufficientMarginError(str(e)) from e
        except (ccxt.RateLimitExceeded, ccxt.DDoSProtection) as e:
            raise RateLimitError(str(e)) from e
        except ccxt.BaseError as e:
            raise BrokerAPIError(str(e)) from e

    _STATUS_MAP = {
        "open": "NEW", "closed": "FILLED",
        "canceled": "CANCELED", "expired": "CANCELED", "rejected": "CANCELED",
    }

    def _normalize_order(self, raw):
        filled = float(raw.get("filled") or 0)
        amount = float(raw.get("amount") or 0)
        status = self._STATUS_MAP.get(raw.get("status"), "NEW")
        if status == "NEW" and 0 < filled < amount:
            status = "PARTIALLY_FILLED"
        return {
            "order_id": raw.get("id"),
            "status": status,
            "filled_qty": filled,
            "avg_price": float(raw.get("average") or raw.get("price") or 0),
            "update_time": int(raw.get("timestamp") or 0),
        }

    def _normalize_position(self, raw):
        contracts = float(raw.get("contracts") or 0)
        side_str = raw.get("side")  # ccxt unified: 'long' | 'short'
        side = 1 if side_str == "long" else (-1 if side_str == "short" else (1 if contracts >= 0 else -1))
        return {
            "side": side,
            "size": abs(contracts),
            "entry_price": float(raw.get("entryPrice") or 0),
        }

    def _normalize_trade(self, raw):
        info = raw.get("info") if isinstance(raw.get("info"), dict) else {}
        # realized PnL isn't part of ccxt's unified trade schema — best-effort
        # extraction from the exchange-specific `info` blob (needs per-broker
        # verification, see class-level caveat above).
        realized_pnl = 0.0
        for key in ("realizedPnl", "closedPnl", "pnl", "profit"):
            if key in info:
                try:
                    realized_pnl = float(info[key])
                    break
                except (TypeError, ValueError):
                    pass
        fee = raw.get("fee") if isinstance(raw.get("fee"), dict) else {}
        return {
            "qty": float(raw.get("amount") or 0),
            "quote_qty": float(raw.get("cost") or 0),
            "commission": float(fee.get("cost") or 0),
            "realized_pnl": realized_pnl,
            "time": int(raw.get("timestamp") or 0),
        }

    def stop_stream(self):
        if hasattr(self, "_stream_stop_event"):
            self._stream_stop_event.set()


def pd_to_ms(value):
    return pd.to_datetime(value).timestamp() * 1000
