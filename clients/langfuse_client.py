import os
import sys
from langfuse import get_client
from langfuse.api.resources.commons.errors.unauthorized_error import UnauthorizedError
from settings.logger_config import logger
from settings import settings

# Получаем значения из настроек
pk = settings.infra.langfuse_public_key or ""
sk = settings.infra.langfuse_secret_key or ""
host = settings.infra.langfuse_host

# Обновляем environ
os.environ.update({
    "LANGFUSE_PUBLIC_KEY": pk,
    "LANGFUSE_SECRET_KEY": sk,
    "LANGFUSE_HOST": host,
    "http_proxy": ""
})

def mask_secret(secret):
    """Показывает только начало и конец ключа для логов"""
    if secret and len(secret) > 8:
        return f"{secret[:5]}...{secret[-5:]}"
    return "EMPTY/INVALID"

try:
    # Инициализация клиента
    langfuse = get_client()

    langfuse.auth_check()

    logger.info("✅ Авторизация Langfuse успешно пройдена")

except UnauthorizedError:
    logger.error("❌ ОШИБКА АВТОРИЗАЦИИ  Langfuse (401): Неверные ключи или хост.")
    logger.error("Проверьте правильность данных в .env или config:")
    logger.error(f"  - Host: {host}")
    logger.error(f"  - Public Key: {mask_secret(pk)} (Длина: {len(sk)})")
    logger.error(f"  - Secret Key: {mask_secret(sk)} (Длина: {len(sk)})")
    sys.exit(1)

except Exception as e:
    logger.error(f"❌ Непредвиденная ошибка при подключении к Langfuse: {e}")
    logger.error(f"  - Host: {host}")
    sys.exit(1)