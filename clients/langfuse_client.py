import os
from langfuse import get_client
from config import LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST
from logger_config import get_logger 

logger = get_logger(__name__)

os.environ.update({
    "LANGFUSE_PUBLIC_KEY": LANGFUSE_PUBLIC_KEY,
    "LANGFUSE_SECRET_KEY": LANGFUSE_SECRET_KEY,
    "LANGFUSE_HOST": LANGFUSE_HOST
})

langfuse = get_client()

if not langfuse.auth_check():
    logger.error("Авторизация langfuse не пройдена. Проверьте переменные окружения.")
    raise SystemExit(1)

logger.debug("Авторизация langfuse успешно пройдена")
