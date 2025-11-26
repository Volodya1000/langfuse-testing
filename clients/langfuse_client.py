import os
from langfuse import get_client
from config import settings
from logger_config import logger

# Обновляем environ, так как SDK langfuse читает из os.environ
os.environ.update({
    "LANGFUSE_PUBLIC_KEY": settings.infra.langfuse_public_key or "",
    "LANGFUSE_SECRET_KEY": settings.infra.langfuse_secret_key or "",
    "LANGFUSE_HOST": settings.infra.langfuse_host,
    "http_proxy": ""
})


langfuse = get_client()

if not langfuse.auth_check():
    logger.error("Авторизация Langfuse не пройдена. Проверьте .env")
    raise SystemExit(1)

logger.info("Авторизация Langfuse успешно пройдена")