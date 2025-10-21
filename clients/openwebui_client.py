import asyncio
import requests
from config import OPENWEBUI_URL, OPENWEBUI_TOKEN, OPENWEBUI_MODEL
from logger_config import logger
import time

proxies = {"http": None, "https": None}

async def call_openwebui_async(question: str, system_prompt: str):
    logger.info("→ Запрос к OpenWebUI: %s", question)

    headers = {
        "Authorization": f"Bearer {OPENWEBUI_TOKEN}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": OPENWEBUI_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
    }

    def _post():
        start_time = time.perf_counter()
        r = requests.post(OPENWEBUI_URL, headers=headers, json=payload, proxies=proxies, timeout=1000)
        r.raise_for_status()
        elapsed = time.perf_counter() - start_time
        logger.info("⏱ Время ответа OpenWebUI: %.3f секунд", elapsed)
        return r.json(), elapsed  # возвращаем ответ и время

    try:
        return await asyncio.to_thread(_post)
    except Exception as e:
        logger.exception("Ошибка при вызове OpenWebUI: %s", e)
        raise
