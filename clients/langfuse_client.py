import os
from langfuse import get_client
from config import LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST
from logger_config import logger

os.environ.update({
    "LANGFUSE_PUBLIC_KEY": LANGFUSE_PUBLIC_KEY,
    "LANGFUSE_SECRET_KEY": LANGFUSE_SECRET_KEY,
    "LANGFUSE_HOST": LANGFUSE_HOST,
    "http_proxy" : ""

})

print(f"HOST:{LANGFUSE_HOST}")

langfuse = get_client()

if not langfuse.auth_check():
    logger.error("Авторизация langfuse не пройдена. Проверьте переменные окружения.")
    raise SystemExit(1)

logger.info("Авторизация langfuse успешно пройдена")
