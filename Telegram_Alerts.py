"""Telegram alert module for live trading notifications.

Setup (one time):
  1. Message @BotFather on Telegram → /newbot → copy the BOT_TOKEN
  2. Send any message to your new bot, then visit:
       https://api.telegram.org/bot<BOT_TOKEN>/getUpdates
     Copy the "id" value from "chat" → that is your CHAT_ID
  3. Create Configs/telegram_config.txt with two lines:
       <BOT_TOKEN>
       <CHAT_ID>

If the config file is missing or incomplete, all send_alert() calls are
silently ignored — the bot continues trading without alerts.
"""
import logging
import multiprocessing
import os

logger = logging.getLogger(__name__)

_CONFIG_FILE = os.path.join("Configs", "telegram_config.txt")

try:
    import requests as _requests
    _REQUESTS_AVAILABLE = True
except ImportError:
    _REQUESTS_AVAILABLE = False
    logger.warning("requests library not found — Telegram alerts disabled.")

_TOKEN: str | None = None
_CHAT_ID: str | None = None
_ENABLED = False


def _load_credentials() -> bool:
    global _TOKEN, _CHAT_ID, _ENABLED
    if not _REQUESTS_AVAILABLE:
        return False
    if not os.path.exists(_CONFIG_FILE):
        logger.debug(
            f"Telegram config not found at {_CONFIG_FILE} — alerts disabled."
        )
        return False
    try:
        with open(_CONFIG_FILE, "r") as f:
            lines = [
                ln.strip()
                for ln in f.readlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
        if len(lines) < 2:
            logger.warning(
                f"{_CONFIG_FILE} must have BOT_TOKEN on line 1 and CHAT_ID on line 2."
            )
            return False
        _TOKEN = lines[0]
        _CHAT_ID = lines[1]
        _ENABLED = True
        if multiprocessing.current_process().name == "MainProcess":
            logger.info("Telegram alerts enabled.")
        else:
            logger.debug("Telegram alerts enabled. (worker process)")
        return True
    except Exception as e:
        logger.warning(f"Failed to load Telegram config: {e}")
        return False


_load_credentials()


def send_alert(message: str) -> bool:
    """Send a message to the configured Telegram chat.

    Returns True on success. Returns False silently if Telegram is not
    configured or if the request fails — never raises.
    """
    if not _ENABLED:
        return False
    try:
        url = f"https://api.telegram.org/bot{_TOKEN}/sendMessage"
        resp = _requests.post(
            url,
            json={"chat_id": _CHAT_ID, "text": message, "parse_mode": "HTML"},
            timeout=5,
        )
        if not resp.ok:
            logger.warning(f"Telegram send failed ({resp.status_code}): {resp.text[:200]}")
            return False
        return True
    except Exception as e:
        logger.warning(f"Telegram alert error: {e}")
        return False


def is_enabled() -> bool:
    return _ENABLED
