# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import logging
import logging.handlers
import os
from datetime import datetime


def setup_logging(log_dir="logs", console_level=logging.INFO):
    """Configure root logger: rotating file (DEBUG) + console (INFO).

    Call once at startup in Main_Binance.py before any other imports log.
    All modules use logging.getLogger(__name__) — they inherit this config.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(
        log_dir, f"trading_{datetime.now().strftime('%Y-%m-%d')}.log"
    )

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.handlers.TimedRotatingFileHandler(
        log_file, when="midnight", backupCount=30, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Replace any handlers added by premature basicConfig calls (e.g. from
    # third-party imports) so our file+console handlers are always in effect.
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(console_handler)

    # Suppress TF C++ messages (must also be set before TF is imported — see Main_Binance.py).
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

    # Silence verbose third-party debug spam — their DEBUG is never useful to us.
    for noisy in (
        "matplotlib", "matplotlib.font_manager",
        "PIL", "PIL.PngImagePlugin", "PIL.Image", "PIL.TiffImagePlugin",
        "urllib3", "urllib3.connectionpool",
        "requests", "requests.packages.urllib3",
        "binance", "websockets", "asyncio",
        "tensorflow", "tensorflow.python", "absl",
        "h5py", "numba", "numexpr",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return root
