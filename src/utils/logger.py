"""
logger.py
Consistent logging across every module — important for the "handling
lengthy simulation logs" part of the System Architecture deliverable.
Writes to console (concise) and to a rotating file (full detail).
"""

import sys
import logging

try:
    from loguru import logger as _logger
    HAS_LOGURU = True
except ImportError:
    _logger = None
    HAS_LOGURU = False

_configured = False


def get_logger(run_name: str = "smart-building"):
    global _configured
    if HAS_LOGURU and _logger is not None:
        if not _configured:
            _logger.remove()
            _logger.add(sys.stdout, level="INFO",
                         format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")
            _logger.add(f"data/{run_name}.log", level="DEBUG", rotation="5 MB", retention=3)
            _configured = True
        return _logger
    else:
        logger = logging.getLogger(run_name)
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", "%H:%M:%S")
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
