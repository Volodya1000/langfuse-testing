import os
from langfuse import get_client
from logger_config import logger
from config import LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST

os.environ.update({
    "LANGFUSE_PUBLIC_KEY": LANGFUSE_PUBLIC_KEY,
    "LANGFUSE_SECRET_KEY": LANGFUSE_SECRET_KEY,
    "LANGFUSE_HOST": LANGFUSE_HOST
})

langfuse = get_client()

if not langfuse.auth_check():
    logger.error("Langfuse auth failed. Проверьте переменные окружения.")
    raise SystemExit(1)

logger.info("Langfuse authenticated")
