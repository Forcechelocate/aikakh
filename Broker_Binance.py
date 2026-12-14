"""python-binance-backed BrokerClient.

Wraps the exact Binance USDT-M futures calls Trader.py used to call
directly (futures_create_order, futures_account, ThreadedWebsocketManager,
...) behind the same BrokerClient interface Broker_CCXT.py implements. This
is what lets Trader.py be a single, broker-agnostic trading engine instead
of a Binance-only one — see Dev_Log/roadmap.md Phase 7.2.

Binance's historical-data path (Loading_Data.py, used by the backtester) is
untouched and does NOT go through this class — this adapter is only for
live/paper trading, where order placement, balance, and position queries
need an authenticated account client rather than the backtester's public,
no-key client.
"""

import logging
import threading

from binance import Client, ThreadedWebsocketManager
from binance.exceptions import BinanceAPIException

from Broker_Base import BrokerAPIError, BrokerClient, InsufficientMarginError, RateLimitError

logger = logging.getLogger(__name__)


class BinanceBrokerClient(BrokerClient):
    def __init__(self, api_key, api_secret, testnet=True):
        self.client = Client(api_key=api_key, api_secret=api_secret, tld="com", testnet=testnet)
        self.testnet = testnet
        self.twm = None

    # ------------------------------------------------------------------
    # Symbols / capabilities
    # ------------------------------------------------------------------

    def supports_futures(self):
        return True

    def normalize_symbol(self, symbol):
        return symbol  # Binance already uses concatenated symbols (BTCUSDT)

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    def get_balance(self, quote_currency="USDT"):
        account = self._call(self.client.futures_account)
        for asset in account.get("assets", []):
            if asset.get("asset") == quote_currency:
                return float(asset.get("availableBalance", 0))
        return 0.0

    def get_ticker_price(self, symbol):
        return float(self._call(self.client.futures_symbol_ticker, symbol=symbol)["price"])

    def set_leverage(self, symbol, leverage):
        self._call(self.client.futures_change_leverage, symbol=symbol, leverage=leverage)

    # ------------------------------------------------------------------
    # Historical data (delegates to the existing, unchanged Binance path)
    # ------------------------------------------------------------------

    def fetch_historical_ohlcv(self, symbol, bar_length, start, end=None):
        from Loading_Data import fetch_historical_data
        return fetch_historical_data(client=self.client, symbol=symbol, bar_length=bar_length,
                                     start=start, end=end)

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def stream_candles(self, symbol, bar_length, on_candle_close, stop_event=None):
        """Blocking — mirrors the exact WebSocket setup start_trading() used
        to do inline, but normalizes each closed kline into the same candle
        dict shape Broker_CCXT.stream_candles() produces (see Broker_Base.py
        module docstring), so Trader.py's callback is identical either way.
        """
        self.twm = ThreadedWebsocketManager(testnet=self.testnet)
        self.twm.start()

        def _on_msg(msg):
            # Skip error/overflow messages — they lack normal kline keys
            # (same guard as the original inline callback, unchanged).
            if msg.get("e") != "kline" or "E" not in msg or "k" not in msg:
                if msg.get("e") == "error" or "m" in msg:
                    logger.warning(f"WebSocket message skipped (non-kline or error): {str(msg)[:200]}")
                return
            k = msg["k"]
            on_candle_close({
                "symbol": symbol,
                "bar_length": bar_length,
                "open_time": k["t"],
                "close_time": k["T"],
                "open": float(k["o"]),
                "high": float(k["h"]),
                "low": float(k["l"]),
                "close": float(k["c"]),
                "volume": float(k["v"]),
                "is_closed": bool(k["x"]),
            })

        self.twm.start_kline_futures_socket(callback=_on_msg, symbol=symbol, interval=bar_length)
        try:
            self.twm.join()
        except KeyboardInterrupt:
            self.stop_stream()
            raise

    def stop_stream(self):
        if self.twm is not None:
            self.twm.stop()

    # ------------------------------------------------------------------
    # Orders — normalized to the schema in Broker_Base.py's module docstring
    # ------------------------------------------------------------------

    def create_order(self, symbol, side, order_type, quantity=None,
                      price=None, stop_price=None, reduce_only=False):
        params = {}
        if quantity is not None:
            params["quantity"] = quantity
        if price is not None:
            params["price"] = price
            if order_type == "LIMIT":
                # Binance requires timeInForce on LIMIT orders — GTC (Good
                # 'Til Canceled) is the standard default. Trader.py itself
                # only ever uses MARKET/STOP_MARKET (neither needs this),
                # but any future LIMIT usage needs this set or Binance
                # rejects the order with APIError -1102.
                params["timeInForce"] = "GTC"
        if stop_price is not None:
            params["stopPrice"] = str(round(stop_price, 2))
        if reduce_only:
            if quantity is None:
                # Binance-native "close the whole position" — no quantity needed.
                params["closePosition"] = "true"
            else:
                params["reduceOnly"] = "true"
        raw = self._call(self.client.futures_create_order, symbol=symbol, side=side,
                         type=order_type, **params)
        return self._normalize_order(raw)

    def cancel_order(self, symbol, order_id):
        return self._call(self.client.futures_cancel_order, symbol=symbol, orderId=order_id)

    def get_order(self, symbol, order_id):
        raw = self._call(self.client.futures_get_order, symbol=symbol, orderId=order_id)
        return self._normalize_order(raw)

    def get_position(self, symbol):
        positions = self._call(self.client.futures_position_information, symbol=symbol)
        for pos in positions:
            amt = float(pos.get("positionAmt", 0))
            if abs(amt) > 1e-6:
                return {
                    "side": 1 if amt > 0 else -1,
                    "size": abs(amt),
                    "entry_price": float(pos.get("entryPrice", 0)),
                }
        return None

    def get_account_trades(self, symbol, start_time):
        raw_trades = self._call(self.client.futures_account_trades, symbol=symbol, startTime=int(start_time))
        return [self._normalize_trade(t) for t in raw_trades]

    # ------------------------------------------------------------------
    # Exception translation + response normalization
    # ------------------------------------------------------------------

    def _call(self, func, **kwargs):
        try:
            return func(**kwargs)
        except BinanceAPIException as e:
            if e.code == -2019:
                raise InsufficientMarginError(str(e)) from e
            if e.code in (-1003, -1008):
                raise RateLimitError(str(e)) from e
            raise BrokerAPIError(str(e)) from e

    def _normalize_order(self, raw):
        return {
            "order_id": raw.get("orderId"),
            "status": raw.get("status", "NEW"),   # Binance already uses NEW/FILLED/PARTIALLY_FILLED/CANCELED
            "filled_qty": float(raw.get("executedQty") or 0),
            "avg_price": float(raw.get("avgPrice") or raw.get("price") or 0),
            "update_time": int(raw.get("updateTime") or 0),
        }

    def _normalize_trade(self, raw):
        return {
            "qty": float(raw.get("qty") or 0),
            "quote_qty": float(raw.get("quoteQty") or 0),
            "commission": float(raw.get("commission") or 0),
            "realized_pnl": float(raw.get("realizedPnl") or 0),
            "time": int(raw.get("time") or 0),
        }
