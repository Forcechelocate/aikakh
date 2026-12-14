# free signals: https://194-242-56-10.sslip.io/m/gh
"""Broker-agnostic exchange interface.

Every broker adapter (Broker_Binance.py for python-binance, Broker_CCXT.py
for the ccxt-backed exchanges) implements this interface. Trader.py (the
live/paper trading engine) talks only to this interface — it never imports
python-binance or ccxt directly — so the same trading engine works with any
broker that has an adapter here.

Normalized dict schemas every adapter must return (so Trader.py never has to
branch on which broker it's talking to):

  Order dict (create_order / get_order):
    {
      "order_id":   str | int,
      "status":     "NEW" | "PARTIALLY_FILLED" | "FILLED" | "CANCELED",
      "filled_qty": float,
      "avg_price":  float,
      "update_time": int,   # epoch milliseconds
    }

  Position dict (get_position) — or None if flat / spot-only broker:
    {"side": 1 | -1, "size": float, "entry_price": float}

  Trade dict (get_account_trades, list of these):
    {
      "qty": float, "quote_qty": float, "commission": float,
      "realized_pnl": float, "time": int,   # epoch milliseconds
    }

  Candle dict (stream_candles callback — already established in Phase 0):
    {
      "symbol": str, "bar_length": str, "open_time": int, "close_time": int,
      "open": float, "high": float, "low": float, "close": float,
      "volume": float, "is_closed": True,
    }
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BrokerAPIError(Exception):
    """Broker-agnostic base for any exchange API failure. Adapters translate
    their native exception (BinanceAPIException, ccxt.BaseError, ...) into
    this hierarchy so Trader.py's retry/error-handling logic never needs to
    import or catch an exchange-specific exception type."""


class InsufficientMarginError(BrokerAPIError):
    """Order rejected for insufficient margin/balance — never retry this one."""


class RateLimitError(BrokerAPIError):
    """Rate limited or exchange temporarily busy — safe to retry after a wait."""


class BrokerClient(ABC):
    """Common operations every broker adapter must provide."""

    @abstractmethod
    def get_balance(self, quote_currency="USDT"):
        """Return free balance of `quote_currency` as a float."""
        raise NotImplementedError

    @abstractmethod
    def get_ticker_price(self, symbol):
        """Return the last traded price for `symbol` as a float."""
        raise NotImplementedError

    @abstractmethod
    def set_leverage(self, symbol, leverage):
        """Set leverage for `symbol`. No-op (with a warning) on spot-only brokers."""
        raise NotImplementedError

    @abstractmethod
    def fetch_historical_ohlcv(self, symbol, bar_length, start, end=None):
        """Return a pandas DataFrame with a DatetimeIndex named 'Date' and
        columns Open, High, Low, Close, Volume, returns, Complete — the same
        schema Loading_Data.fetch_historical_data already produces.
        """
        raise NotImplementedError

    @abstractmethod
    def stream_candles(self, symbol, bar_length, on_candle_close, stop_event=None):
        """Block, invoking on_candle_close(candle_dict) whenever a bar closes.
        See module docstring for the candle_dict schema.
        Set stop_event (threading.Event) to stop the loop from another thread.
        """
        raise NotImplementedError

    @abstractmethod
    def stop_stream(self):
        """Stop a stream_candles() loop started on another thread. Safe to
        call even if no stream is running."""
        raise NotImplementedError

    @abstractmethod
    def create_order(self, symbol, side, order_type, quantity=None,
                      price=None, stop_price=None, reduce_only=False):
        """Place an order. Returns the normalized order dict (see module
        docstring). quantity=None + reduce_only=True means "close the whole
        position" where the exchange supports that natively (e.g. Binance's
        closePosition); adapters that don't support it must resolve the
        current position size themselves.
        """
        raise NotImplementedError

    @abstractmethod
    def cancel_order(self, symbol, order_id):
        raise NotImplementedError

    @abstractmethod
    def get_order(self, symbol, order_id):
        """Returns the normalized order dict (see module docstring)."""
        raise NotImplementedError

    @abstractmethod
    def get_position(self, symbol):
        """Return the normalized position dict (see module docstring), or
        None on spot-only brokers / no open position."""
        raise NotImplementedError

    @abstractmethod
    def get_account_trades(self, symbol, start_time):
        """Returns a list of normalized trade dicts (see module docstring)."""
        raise NotImplementedError

    @abstractmethod
    def supports_futures(self):
        raise NotImplementedError

    @abstractmethod
    def normalize_symbol(self, symbol):
        """Convert a Binance-style concatenated symbol (BTCUSDT) or an
        already-unified symbol (BTC/USDT) into this broker's expected form.
        """
        raise NotImplementedError


def klines_to_dataframe(rows):
    """Shared helper: [[ts_ms, open, high, low, close, volume], ...] -> DataFrame.

    Produces the same schema Loading_Data.fetch_historical_data returns,
    so backtesting/strategy code needs no broker-specific branching.
    """
    data = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    data["Date"] = pd.to_datetime(data["Date"], unit="ms")
    data.set_index("Date", inplace=True)
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["returns"] = np.log(data["Close"] / data["Close"].shift(1))
    data["Complete"] = [True] * (len(data) - 1) + [False]
    return data
