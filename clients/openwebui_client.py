import httpx
import time
from config import settings
from logger_config import logger


async def call_openwebui_async(question: str, system_prompt: str, log_prefix: str = ""):
    """
    Асинхронный вызов OpenWebUI API.
    """
    # Добавляем пробел к префиксу, если он есть
    prefix = f"{log_prefix} " if log_prefix else ""

    # logger.debug(f"{prefix}→ Sending Request...") # Можно раскомментировать для отладки

    headers = {
        "Authorization": f"Bearer {settings.infra.openwebui_token}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": settings.current.openwebui_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
    }

    start_time = time.perf_counter()

    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            response = await client.post(
                settings.infra.openwebui_url,
                headers=headers,
                json=payload
            )
            response.raise_for_status()

            elapsed = time.perf_counter() - start_time

            # Лог с префиксом!
            logger.info(f"{prefix}⏱ OpenWebUI ответил за {elapsed:.3f} сек")

            return response.json(), elapsed

        except httpx.HTTPStatusError as e:
            logger.error(f"{prefix}HTTP Error: {e.response.status_code}")
            raise
        except Exception as e:
            logger.exception(f"{prefix}Connection Error: {e}")
            raise