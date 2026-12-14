# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
Phase 7.2 tests — FuturesTrader (Trader.py) against a fake, in-memory
BrokerClient. No network, no API keys: these tests prove the order-routing
and risk-management logic is correct broker-agnostically — the same trader
class works with Binance, OKX, Bybit, or any other adapter, since it never
imports python-binance or ccxt itself.

Run with:  pytest tests/test_trader.py -v
"""

from datetime import datetime, timedelta

import pandas as pd
import pytest

import Telegram_Alerts
from Broker_Base import BrokerClient
from Trader import FuturesTrader


@pytest.fixture(autouse=True)
def _no_real_telegram(monkeypatch):
    """This project's Configs/telegram_config.txt has real credentials, so
    Telegram_Alerts.send_alert() would otherwise make a genuine network call
    (5s timeout each) on every trade/alert these tests trigger. Unit tests
    must not depend on real network — mock it out for every test in this file."""
    monkeypatch.setattr(Telegram_Alerts, "send_alert", lambda *a, **kw: True)


class FakeBrokerClient(BrokerClient):
    """In-memory BrokerClient test double. Fills every order immediately
    at a fixed price and tracks a single net position, mirroring how a
    real exchange's futures account behaves closely enough to exercise
    FuturesTrader's order-sequencing logic."""

    def __init__(self, balance=10_000.0, price=50_000.0):
        self.balance = balance
        self.price = price
        self.net_qty = 0.0         # signed: positive = long, negative = short
        self.orders = []           # every create_order call, in order
        self.cancelled_order_ids = []
        self._next_order_id = 1
        self.leverage_calls = []
        self.stream_stopped = False

    def supports_futures(self):
        return True

    def normalize_symbol(self, symbol):
        return symbol

    def get_balance(self, quote_currency="USDT"):
        return self.balance

    def get_ticker_price(self, symbol):
        return self.price

    def set_leverage(self, symbol, leverage):
        self.leverage_calls.append((symbol, leverage))

    def fetch_historical_ohlcv(self, symbol, bar_length, start, end=None):
        n = 300
        idx = pd.date_range("2026-01-01", periods=n, freq="5min")
        df = pd.DataFrame({
            "Open": self.price, "High": self.price, "Low": self.price,
            "Close": self.price, "Volume": 1.0,
            "returns": 0.0, "Complete": [True] * (n - 1) + [False],
        }, index=idx)
        df.index.name = "Date"
        return df

    def stream_candles(self, symbol, bar_length, on_candle_close, stop_event=None):
        raise NotImplementedError("not exercised by these unit tests")

    def stop_stream(self):
        self.stream_stopped = True

    def create_order(self, symbol, side, order_type, quantity=None,
                      price=None, stop_price=None, reduce_only=False):
        if quantity is None:
            # Close-whole-position style (Binance closePosition / reduce_only
            # stop): quantity is whatever is currently open.
            quantity = abs(self.net_qty)
        order_id = self._next_order_id
        self._next_order_id += 1

        # Only MARKET orders fill instantly in this fake; STOP_MARKET orders
        # rest as "NEW" (pending), same as a real exchange — none of the
        # current tests trigger a stop, so it should never flip to FILLED
        # on its own (that would make _check_stop_hit() close the position
        # again on the very next execute_trades() call, which happened
        # here before this fix).
        if order_type == "MARKET":
            delta = quantity if side == "BUY" else -quantity
            self.net_qty = round(self.net_qty + delta, 8)
            status = "FILLED"
        else:
            status = "NEW"

        order = {
            "order_id": order_id, "status": status,
            "filled_qty": quantity if status == "FILLED" else 0.0,
            "avg_price": self.price,
            "update_time": int(datetime.utcnow().timestamp() * 1000),
        }
        self.orders.append({"symbol": symbol, "side": side, "order_type": order_type,
                            "quantity": quantity, "stop_price": stop_price,
                            "reduce_only": reduce_only, **order})
        return order

    def cancel_order(self, symbol, order_id):
        self.cancelled_order_ids.append(order_id)
        return {"order_id": order_id, "status": "CANCELED"}

    def get_order(self, symbol, order_id):
        for o in self.orders:
            if o["order_id"] == order_id:
                return o
        return {"order_id": order_id, "status": "FILLED", "filled_qty": 0,
                "avg_price": 0, "update_time": 0}

    def get_position(self, symbol):
        if abs(self.net_qty) < 1e-9:
            return None
        return {"side": 1 if self.net_qty > 0 else -1, "size": abs(self.net_qty),
                "entry_price": self.price}

    def get_account_trades(self, symbol, start_time):
        return [{
            "qty": abs(self.orders[-1]["quantity"]) if self.orders else 0.0,
            "quote_qty": abs(self.orders[-1]["quantity"]) * self.price if self.orders else 0.0,
            "commission": 0.5,
            "realized_pnl": 0.0,
            "time": int(datetime.utcnow().timestamp() * 1000),
        }]


def _make_trader(broker=None, **overrides):
    broker = broker or FakeBrokerClient()
    kwargs = dict(
        broker=broker, broker_name="Fake", symbol="BTCUSDT", bar_length="5m",
        parameters=(), units=0.1,
        stop_trade_date=datetime.utcnow() + timedelta(days=1),
        Total_stop_loss=1000, stop_loss_pct=0.02, Total_Take_Profit=1000,
        Position_Long=True, Position_Neutral=True, Position_Short=True,
        max_trades=100, position=0, leverage=2, strategy="RSI_Bollinger",
        use_testnet=True, market_type="future",
    )
    kwargs.update(overrides)
    return FuturesTrader(**kwargs)


# ---------------------------------------------------------------------------
# Construction / balance / reconciliation
# ---------------------------------------------------------------------------

def test_trader_reads_balance_through_broker():
    broker = FakeBrokerClient(balance=4705.40)
    trader = _make_trader(broker=broker)
    assert trader._start_balance == 4705.40


def test_reconcile_position_flat():
    broker = FakeBrokerClient()
    trader = _make_trader(broker=broker)
    trader._reconcile_position()
    assert trader.position == 0


def test_reconcile_position_picks_up_existing_long():
    broker = FakeBrokerClient()
    broker.net_qty = 0.25
    trader = _make_trader(broker=broker, position=0)
    trader._reconcile_position()
    assert trader.position == 1
    assert trader.units == 0.25


# ---------------------------------------------------------------------------
# Order routing — the core "does the engine talk to any broker correctly" proof
# ---------------------------------------------------------------------------

def _set_signal(trader, signal, price=50_000.0):
    trader.prepared_data = pd.DataFrame({
        "Close": [price], "position": [signal],
    })


def test_going_long_from_flat_places_market_buy_and_stop():
    broker = FakeBrokerClient()
    trader = _make_trader(broker=broker)
    _set_signal(trader, 1)

    trader.execute_trades()

    assert trader.position == 1
    market_orders = [o for o in broker.orders if o["order_type"] == "MARKET"]
    assert len(market_orders) == 1
    assert market_orders[0]["side"] == "BUY"
    assert market_orders[0]["quantity"] == pytest.approx(0.1)

    stop_orders = [o for o in broker.orders if o["order_type"] == "STOP_MARKET"]
    assert len(stop_orders) == 1
    assert stop_orders[0]["side"] == "SELL"
    assert stop_orders[0]["reduce_only"] is True
    # Trader.py calls create_order(quantity=None, reduce_only=True) for the
    # stop — close-whole-position style; this fake resolves that to the
    # currently open size, same as a real exchange's closePosition would.
    assert stop_orders[0]["quantity"] == pytest.approx(0.1)


def test_reversal_long_to_short_doubles_quantity():
    broker = FakeBrokerClient()
    trader = _make_trader(broker=broker)
    _set_signal(trader, 1)
    trader.execute_trades()
    assert trader.position == 1

    _set_signal(trader, -1)
    trader.execute_trades()

    assert trader.position == -1
    market_orders = [o for o in broker.orders if o["order_type"] == "MARKET"]
    # second market order is the reversal: SELL 2x units
    assert market_orders[1]["side"] == "SELL"
    assert market_orders[1]["quantity"] == pytest.approx(0.2)


def test_going_neutral_closes_long():
    broker = FakeBrokerClient()
    trader = _make_trader(broker=broker)
    _set_signal(trader, 1)
    trader.execute_trades()
    assert trader.position == 1

    _set_signal(trader, 0)
    trader.execute_trades()

    assert trader.position == 0
    market_orders = [o for o in broker.orders if o["order_type"] == "MARKET"]
    assert market_orders[-1]["side"] == "SELL"
    assert market_orders[-1]["quantity"] == pytest.approx(0.1)


def test_position_long_disabled_blocks_long_entry():
    broker = FakeBrokerClient()
    trader = _make_trader(broker=broker, Position_Long=False)
    _set_signal(trader, 1)

    trader.execute_trades()

    assert trader.position == 0
    assert not broker.orders


# ---------------------------------------------------------------------------
# Risk management
# ---------------------------------------------------------------------------

def test_daily_loss_limit_blocks_new_entries():
    broker = FakeBrokerClient()
    trader = _make_trader(broker=broker, max_daily_loss_pct=0.01)
    trader._daily_loss_limit = 10.0
    trader._daily_pnl = -20.0
    assert trader._check_daily_loss_limit() is False
    assert trader._daily_halted is True


def test_circuit_breaker_closes_position_and_stops_stream():
    broker = FakeBrokerClient()
    trader = _make_trader(broker=broker, max_total_drawdown=0.01)
    _set_signal(trader, 0)   # only needed so report_trade() has prepared_data to read
    trader._total_drawdown_limit = 5.0
    trader.position = 1
    trader.filled_units = 0.1
    trader.cum_profits = -10.0

    trader._check_circuit_breaker()

    assert trader.position == 0
    assert broker.stream_stopped is True
    market_orders = [o for o in broker.orders if o["order_type"] == "MARKET"]
    assert market_orders[-1]["side"] == "SELL"


# ---------------------------------------------------------------------------
# Streaming plumbing — normalized candle dict drives the same code path
# regardless of which broker produced it
# ---------------------------------------------------------------------------

def test_on_candle_close_updates_data_and_runs_strategy_on_complete_bar():
    broker = FakeBrokerClient()
    trader = _make_trader(broker=broker)
    trader.get_most_recent(symbol="BTCUSDT", interval="5m", days="1")
    last_open_time = trader.data.index[-1]

    candle = {
        "symbol": "BTCUSDT", "bar_length": "5m",
        "open_time": int(last_open_time.timestamp() * 1000),
        "close_time": int(last_open_time.timestamp() * 1000) + 5 * 60 * 1000,
        "open": 50_000.0, "high": 50_100.0, "low": 49_900.0, "close": 50_050.0,
        "volume": 12.5, "is_closed": True,
    }
    trader._on_candle_close(candle)

    assert trader.data.loc[last_open_time, "Close"] == 50_050.0
    # a properly-typed DatetimeIndex means the live tick UPDATED the existing
    # row in place rather than appending a duplicate (see Dev_Log/progress.md
    # for the int64-index bug this replaced).
    assert not trader.data.index.duplicated().any()
