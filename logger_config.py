import sys
import logging
from pathlib import Path
from config import settings  # Импортируем объект настроек

# Цвета для консоли
RESET = "\033[0m"
COLOR_MAP = {
    "DEBUG": "\033[36m",  # Cyan
    "INFO": "\033[32m",  # Green
    "WARNING": "\033[33m",  # Yellow
    "ERROR": "\033[31m",  # Red
    "CRITICAL": "\033[41m",  # Red Background
}


class ColoredFormatter(logging.Formatter):
    """Форматтер, окрашивающий уровень лога"""

    def format(self, record):
        color = COLOR_MAP.get(record.levelname, RESET)
        # Сохраняем оригинальное имя уровня, чтобы не красить его дважды при повторном использовании
        original_levelname = record.levelname
        record.levelname = f"{color}{record.levelname}{RESET}"
        formatted = super().format(record)
        record.levelname = original_levelname
        return formatted


LOG_FORMAT = "%(asctime)s [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s"

# Инициализация логгера
logger = logging.getLogger("project_logger")

# Устанавливаем уровень из конфига (преобразуем в верхний регистр на всякий случай)
logger.setLevel(settings.log.level.upper())
logger.propagate = False

# Очистка старых обработчиков (чтобы не дублировались при перезагрузке)
logger.handlers.clear()

# --- 1. Обработчик для консоли (с цветами) ---
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(ColoredFormatter(LOG_FORMAT))
logger.addHandler(console_handler)

# --- 2. Обработчик для файла (обычный текст) ---
if settings.log.to_file:
    # Определяем путь: если задан в конфиге - берем его, иначе "app.log" в корне
    log_path = settings.log.file_path if settings.log.file_path else Path("app.log")

    try:
        # Создаем папку для логов, если её нет (например, logs/app.log)
        if log_path.parent.name:  # Если путь содержит директории
            log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(file_handler)
    except Exception as e:
        # Если не удалось создать файл (нет прав и т.д.), пишем в консоль ошибку, но не падаем
        print(f"{COLOR_MAP['ERROR']}Ошибка создания лог-файла по пути {log_path}: {e}{RESET}")