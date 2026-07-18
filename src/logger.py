from __future__ import annotations

from logging import FileHandler, Formatter, StreamHandler, getLogger, INFO
from logging.handlers import TimedRotatingFileHandler

from src.config import LOG_DIR

LOG_FILE = LOG_DIR / "project.log"

logger = getLogger("CyberThreatDetection")
logger.setLevel(INFO)

if not logger.handlers:
    file_handler = TimedRotatingFileHandler(
        LOG_FILE,
        when="midnight",
        interval=1,
        backupCount=7,
        encoding="utf-8",
    )
    file_handler.setFormatter(
        Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    console_handler = StreamHandler()
    console_handler.setFormatter(
        Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
