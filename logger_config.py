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

# Вывод отладочной информации (можно убрать, когда всё заработает)
print(f"DEBUG INFO: Log settings loaded from {settings.log.__class__.__module__}")

# --- 2. Обработчик для файла (обычный текст) ---

# ИСПОЛЬЗУЕМ БЕЗОПАСНОЕ ПОЛУЧЕНИЕ НАСТРОЕК (getattr)
# Это предотвращает ошибку AttributeError, если в классе настроек нет этих полей
should_log_to_file = getattr(settings.log, "to_file", False)
configured_path = getattr(settings.log, "file_path", "app.log")

if should_log_to_file:
    # Если путь пустой или None, используем дефолтный
    raw_path = configured_path if configured_path else "app.log"
    log_path = Path(raw_path)

    try:
        # Создаем папку для логов, если путь содержит директории (например logs/app.log)
        # resolve().parent гарантирует получение родительской папки даже для относительных путей
        if log_path.parent:
            log_path.resolve().parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(file_handler)

        # Выводим подтверждение в консоль
        print(f"{COLOR_MAP['INFO']}Логирование в файл включено: {log_path.resolve()}{RESET}")

    except Exception as e:
        print(f"{COLOR_MAP['ERROR']}Ошибка создания лог-файла по пути {log_path}: {e}{RESET}")