> 📊 **free trading signals — daily picks** · [daily picks](https://194-242-56-10.sslip.io/m/gh)

# Dara_Algo — Crypto Algorithmic Trading System

An open-source Python framework for building, validating, and running rule-based crypto trading strategies. It bundles 90+ strategies, walk-forward optimisation against a locked holdout set, and live/paper execution on Binance USDT-M futures.

Companion code for *Algorithmic Trading Strategies: A Step-by-Step Guide into the World of Quants*.

> **Educational software.** No performance is claimed, promised, or implied.
> Read the [Risk Warning](#risk-warning) before running anything against real
> capital.

---

## What it does

**Live / paper trading** — Trades Binance USDT-M futures over WebSocket with dynamic position sizing, a daily loss limit, a drawdown circuit breaker, and state persistence—so restarting mid-trade won't orphan an open position.

**Backtesting** — Walk-forward cross-validation with a holdout window the optimiser never sees, minimum-trade-count gates (so a small-sample fluke can't win the parameter search), and slippage plus funding-rate cost accounting.

**Strategy selection** — Tournament mode: optimise N candidate strategies, rank them by holdout Sharpe, and write the winner to disk for the trader to pick up.

**Multi-exchange** — Backtesting and strategy selection run on Binance, OKX, Bybit, MEXC, KuCoin, Kraken, and Coinbase via `ccxt`. Live and paper trading are Binance-only for now. One `broker=` key in the config picks the exchange.

**Alerts** — Telegram notifications for entries, exits, daily summary, and circuit-breaker trips.

**ML components (experimental)** — Random Forest / XGBoost direction classifiers and LSTM/GRU forecasting. This is research code, disabled by default, and not part of the rule-based trading path.

---

## Requirements

Python 3.10 or newer.

---

## Quick start

### 1. Install

```bash
git clone https://github.com/Pasha0313/Algo_Trading.git
cd Algo_Trading
pip install -r requirements_windows_cpu.txt     # or linux_gpu_requirements.txt
```

### 2. Credentials

Set the environment variables:

```bash
export BINANCE_API_KEY="..."
export BINANCE_SECRET_KEY="..."
```

For paper trading, generate keys at
[testnet.binancefuture.com](https://testnet.binancefuture.com).

Optional Telegram alerts:

```bash
export TELEGRAM_BOT_TOKEN="..."
export TELEGRAM_CHAT_ID="..."
```

If those environment variables aren't set, the loader falls back to
`Configs/KEY.txt` (API key on line 1, secret on line 2) and
`Configs/telegram_config.txt` (token on line 1, chat ID on line 2). Both files
are gitignored. Environment variables are preferred—they're never written to
disk and are harder to commit by accident.

See `.env.example` for the full list.

### 3. Configure

Edit `Configs/Config.txt`:

```
broker=binance              # binance | okx | bybit | mexc | kucoin | kraken | coinbase
symbol=BTCUSDT
bar_length=15m
strategy=EMA_ADX
Perform_Trading=True        # live / paper trading
Perform_BackTesting=False   # backtest mode
allow_live_trading=False    # True = real money (second gate; keep False to stay on testnet)
```

`allow_live_trading` is a deliberate second gate. With only
`Perform_Trading=True`, the system runs against the testnet. Trading real funds
requires both flags.

### 4. Run

```bash
python Main.py
```

---

## Modes

| Config flag | What it does |
|---|---|
| `Perform_BackTesting=True` | Backtest + walk-forward optimisation |
| `Perform_Trading=True` | Live or paper trading (testnet when `allow_live_trading=False`) |
| `Perform_MLBackTesting=True` | ML classifier backtest (Random Forest / XGBoost) |
| `Optimize_All=True` | Grid-search across all strategies and bar lengths |
| `Perform_StrategySelection=True` | Tournament mode: optimise N candidates, rank by holdout Sharpe |

---

## Strategy Selector

```
Perform_StrategySelection=True
selection_strategies=SuperTrend,Keltner_Stochastic_RSI,EMA_ADX
```

Leave `selection_strategies` empty to use the built-in defaults, which are
curated per timeframe (1m / 3m / 5m / 15m). Results and best parameters are
written to `Optimize/strategy_selection.json`.

Recommended settings:

```
test_days=90          # minimum — 30 days gives folds too small for the min_trades gate
opt_min_trades=15     # 30 is too strict for short-timeframe crossover strategies
opt_n_splits=4        # slightly larger folds
```

**A note on interpreting the output.** The selector reports the holdout Sharpe
of the winning candidate. That number has not been corrected for the fact that
you searched across N strategies to find it. Before treating a high Sharpe as
real, apply a multiple-testing correction such as the Deflated Sharpe Ratio.
A selector that searches enough candidates will always produce an
impressive-looking winner.

---

## Architecture

```
Main.py                        Entry point — reads broker= from Config.txt
Main_Binance.py                Orchestration for every broker (backtest and selection
                               on all 7; live/paper trading is Binance-only)
Trader.py                      Live trading loop, risk management, state
Broker_Base.py                 BrokerClient interface every adapter implements
Broker_Binance.py              python-binance adapter
Broker_CCXT.py                 ccxt adapter for OKX/Bybit/MEXC/KuCoin/Kraken/Coinbase
Back_Testing.py                Backtesting engine + optimiser
Back_Testing_Base.py           Base class (indicators, regime filter)
Back_Testing_MLClass.py        ML strategy wrapper
Back_Testing_ML_BN.py          ML strategy backtesting (Binance-only)
Strategy.py                    Indicator strategy definitions
Strategy_modular.py            Modular strategy composition
Strategy_Selector.py           Tournament mode — rank candidates by holdout Sharpe
Strategy_Optimizer.py          Grid-search across strategies and bar lengths
Indicators.py                  Technical indicator library
Validate_BN.py                 Strategy validation (regime, bear market, walk-forward)
Retrain_BN.py                  Retraining pipeline — redeploys only if new Sharpe
                               is at least 90% of the previous one
Forecast_Models.py             LSTM/GRU forecasting models
Forecast_Models_Tuner.py       Forecast hyperparameter tuning
Loading_Config.py              Config parsing and validation
Loading_Data.py                Data fetching, local cache, validation
Config_Check.py                Config sanity checks
Logger.py                      Logging setup (file + console)
Telegram_Alerts.py             Telegram alert module
Configs/Config.txt             Main config — broker= selects the exchange
Configs/strategies_config.json Strategy parameter definitions and search ranges
tests/                         pytest suite
```

Modules keeping the `_BN` suffix call the `python-binance` client directly and
are Binance-specific. Everything else is broker-agnostic through
`Broker_Base` / `Broker_CCXT`.

---

## Tests

```bash
pytest tests/
```

---

## Risk Warning

This software is provided for educational and research purposes. Algorithmic
trading carries significant risk of financial loss, and leveraged futures
trading can lose more than the initial deposit.

Backtest results do not predict live results. Nothing in this repository,
its documentation, or its output constitutes financial, investment, or trading
advice. You are solely responsible for any use you make of this code and for
any losses that result.

Always run on paper trading first, and understand every strategy before
deploying it with real capital.

---

## Security

Never commit `.env`, `Configs/KEY.txt`, or `Configs/telegram_config.txt` — all
three are gitignored. If you expose API keys, revoke them immediately at
[Binance API Management](https://www.binance.com/en/my/settings/api-management).

Restrict your API keys to futures trading only and disable withdrawals.

---

## License

MIT — see [LICENSE](LICENSE).

---

## Related

- Book: [Algorithmic Trading Strategies: A Step-by-Step Guide into the World of Quants](https://www.amazon.com/dp/B0DYJX9JY4)
- Video walkthroughs: [youtube.com/@Dara.Bot.8](https://www.youtube.com/@Dara.Bot.8)


---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)
