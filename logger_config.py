import os
import sys
import logging
from config import LOG_LEVEL, LOG_TO_FILE

# Получаем путь к папке, где находится исполняемый файл
BASE_DIR = os.path.dirname(os.path.abspath(sys.argv[0]))
LOG_FILE_PATH = os.path.join(BASE_DIR, "app.log")

# Цвета для консоли
RESET = "\033[0m"
COLOR_MAP = {
    "DEBUG": "\033[36m",
    "INFO": "\033[32m",
    "WARNING": "\033[33m",
    "ERROR": "\033[31m",
    "CRITICAL": "\033[41m",
}

class ColoredFormatter(logging.Formatter):
    def format(self, record):
        color = COLOR_MAP.get(record.levelname, RESET)
        record.levelname = f"{color}{record.levelname}{RESET}"
        return super().format(record)

LOG_FORMAT = "%(asctime)s [%(levelname)s] [%(filename)s:%(lineno)d] %(name)s: %(message)s"

# Глобальный логгер проекта
logger = logging.getLogger("project_logger")
logger.setLevel(LOG_LEVEL)
logger.propagate = False  # чтобы не дублировались логи к root

if not logger.hasHandlers():
    # Консольный обработчик
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(ColoredFormatter(LOG_FORMAT))
    logger.addHandler(console_handler)

    # Файловый обработчик
    if LOG_TO_FILE:
        file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(file_handler)


def get_logger(name: str | None = None) -> logging.Logger:
    """
    Возвращает логгер проекта с нужным именем.
    Если имя не указано, используется глобальный logger.
    """
    if name:
        return logger.getChild(name)
    return logger
