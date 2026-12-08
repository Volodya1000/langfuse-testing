import sys
import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler
from settings.log_settings import LogSettings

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
        original_levelname = record.levelname
        record.levelname = f"{color}{record.levelname}{RESET}"
        formatted = super().format(record)
        record.levelname = original_levelname
        return formatted


LOG_FORMAT = "%(asctime)s [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s"


def setup_logging(log_settings: LogSettings):
    """Функция настройки логгера. Вызывать один раз при старте приложения."""

    # Можно использовать root логгер, чтобы захватить логи библиотек тоже
    # logger = logging.getLogger()
    # Но если нужен изолированный, оставляем именованный:
    logger = logging.getLogger("project_logger")

    logger.setLevel(log_settings.level.upper())
    logger.propagate = False
    logger.handlers.clear()

    # 1. Консоль
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(ColoredFormatter(LOG_FORMAT))
    logger.addHandler(console_handler)

    # 2. Файл (если включено)
    if log_settings.to_file:
        try:
            log_path = Path(log_settings.file_path)
            if log_path.parent:
                log_path.resolve().parent.mkdir(parents=True, exist_ok=True)

            # Логика перезаписи vs Ротация
            mode = "w" if log_settings.overwrite else "a"

            # Если включена перезапись, ротация обычно не имеет смысла,
            # но RotatingFileHandler умеет работать и так.

            file_handler = RotatingFileHandler(
                log_path,
                mode=mode,
                maxBytes=log_settings.rotation_size_mb * 1024 * 1024,  # Перевод в байты
                backupCount=log_settings.backup_count,
                encoding="utf-8"
            )

            file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
            logger.addHandler(file_handler)

            # Не используем print, а пишем сразу в консольный хендлер логгера (или sys.stdout)
            # Но так как логгер еще настраивается, print допустим для отладки старта
            print(f"{COLOR_MAP['INFO']}Logging to file: {log_path.resolve()} (Mode: {mode}){RESET}")

        except Exception as e:
            print(f"{COLOR_MAP['ERROR']}Failed to setup file logging: {e}{RESET}")

    return logger


# Создаем экземпляр логгера
logger = logging.getLogger("project_logger")
