from __future__ import annotations

import logging
import multiprocessing
import os
from logging.handlers import QueueHandler

from .paths import app_path

_logger: logging.Logger | None = None


def get_logger() -> logging.Logger:
    global _logger
    if _logger is None:
        _logger = logging.getLogger("scriptdirector")
        _logger.setLevel(logging.INFO)
        _logger.propagate = False
    return _logger


logger = get_logger()

_FORMATTER = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s")


def setup_logging(
    console: bool = True,
    file: bool = True,
    log_queue: multiprocessing.Queue | None = None,
    log_file: str | None = None,
    clear_existing: bool = True,
) -> logging.Logger:
    if clear_existing:
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(_FORMATTER)
        logger.addHandler(stream_handler)
    if file:
        file_handler = logging.FileHandler(
            os.path.abspath(log_file if log_file else app_path("log.log")),
            mode="w",
            encoding="utf-8",
        )
        file_handler.setFormatter(_FORMATTER)
        logger.addHandler(file_handler)
    if log_queue is not None:
        logger.addHandler(QueueHandler(log_queue))
    return logger


def setup_subprocess_logging(log_queue: multiprocessing.Queue) -> logging.Logger:
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    logger.addHandler(QueueHandler(log_queue))
    return logger
