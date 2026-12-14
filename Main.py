# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
# =============================================================================
# ENTRY POINT — run this file to start the bot:  python Main.py
#
# Broker selection lives in ONE place: the `broker` field in
# Configs/Config.txt. Set it to one of:
#   Binance                                    → live/paper trading + backtesting
#   OKX / Bybit / MEXC / KuCoin / Kraken / Coinbase
#                                               → backtesting / strategy selection
#                                                 only (live/paper trading not
#                                                 built yet — see
#                                                 Dev_Log/roadmap.md Phase 7.2)
#
# Do NOT run Main_Binance.py directly — it expects to be called from here.
# =============================================================================
from Main_Binance import run_binance

if __name__ == "__main__":
    run_binance()
