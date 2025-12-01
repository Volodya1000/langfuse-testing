import httpx
import time
import json
from typing import Dict, Any, Tuple
from settings.logger_config import logger
from settings import settings


async def call_openwebui_async(question: str, system_prompt: str, log_prefix: str = "") -> Tuple[Dict[str, Any], float]:
    """
    Универсальный клиент OpenWebUI.
    1. Пытается получить обычный JSON (синхронный режим).
    2. Если получает стрим (SSE), собирает его в один ответ.
    """
    prefix = f"{log_prefix} " if log_prefix else ""

    headers = {
        "Authorization": f"Bearer {settings.infra.openwebui_token}",
        "Content-Type": "application/json"
    }

    # Мы просим stream: False, но Pipeline может это проигнорировать и прислать стрим.
    payload = {
        "model": settings.current.openwebui_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ],
        "stream": False
    }

    start_time = time.perf_counter()

    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            # Делаем запрос. Используем .post (не .stream), так как нам все равно нужен
            # полный ответ для расчета метрик, мы не отдаем его пользователю по буквам.
            response = await client.post(
                settings.infra.openwebui_url,
                headers=headers,
                json=payload
            )
            response.raise_for_status()

            elapsed = time.perf_counter() - start_time
            content_text = response.text

            # --- ВАРИАНТ 1: Обычный JSON (Синхронная модель) ---
            try:
                # Если это валидный JSON, просто возвращаем его
                data = json.loads(content_text)

                # Иногда OpenWebUI возвращает JSON, но внутри stream-like структура (редко, но бывает)
                # Проверим, есть ли там контент
                if "choices" in data and len(data["choices"]) > 0:
                    logger.info(f"{prefix}⏱ OpenWebUI (Standard JSON) ответил за {elapsed:.3f} сек")
                    return data, elapsed
            except json.JSONDecodeError:
                # Если ошибка, значит это не JSON, а скорее всего SSE стрим
                pass

            # --- ВАРИАНТ 2: Стрим (SSE / NDJSON) ---
            # Это формат:
            # data: {"choices": [{"delta": {"content": "Hello"}}]}
            # data: {"choices": [{"delta": {"content": " World"}}]}
            # ...

            logger.debug(f"{prefix}🔄 Ответ не является JSON, парсим как Stream...")

            collected_text = []
            collected_sources = []

            for line in content_text.splitlines():
                line = line.strip()

                # Игнорируем пустые строки и маркер конца
                if not line or line == "data: [DONE]":
                    continue

                # Убираем префикс "data: " если он есть
                if line.startswith("data: "):
                    json_str = line[6:]
                else:
                    # Некоторые кастомные пайплайны могут слать JSON без "data: "
                    json_str = line

                try:
                    chunk = json.loads(json_str)

                    # 1. Извлекаем текст
                    if "choices" in chunk and len(chunk["choices"]) > 0:
                        choice = chunk["choices"][0]
                        # В стриме текст обычно в 'delta', в обычном ответе в 'message'
                        delta = choice.get("delta", {})
                        message = choice.get("message", {})

                        # Берем контент откуда угодно
                        content_part = delta.get("content") or message.get("content") or ""
                        if content_part:
                            collected_text.append(content_part)

                    # 2. Извлекаем источники (sources/citations)
                    # OpenWebUI часто шлет их в отдельном поле или в message
                    # Проверяем на верхнем уровне
                    if "sources" in chunk:
                        collected_sources.extend(chunk["sources"])

                    # Проверяем внутри choices (иногда бывает там)
                    if "choices" in chunk and len(chunk["choices"]) > 0:
                        if "sources" in chunk["choices"][0]:
                            collected_sources.extend(chunk["choices"][0]["sources"])

                except json.JSONDecodeError:
                    # Если строка совсем мусорная, пропускаем
                    continue

            full_answer = "".join(collected_text)

            if not full_answer and not collected_sources:
                # Если вообще ничего не достали, значит формат совсем плохой
                logger.error(f"{prefix}❌ Не удалось распарсить ответ:\n{content_text[:200]}...")
                raise ValueError("Empty or invalid response from LLM")

            logger.info(f"{prefix}⏱ OpenWebUI (Stream Reconstructed) ответил за {elapsed:.3f} сек. Len: {len(full_answer)}")

            # Формируем структуру, как будто это был обычный JSON
            # Это нужно, чтобы dataset_runner.py не переписывать
            fake_response = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": full_answer
                        },
                        "finish_reason": "stop"
                    }
                ],
                "sources": collected_sources,
                # Добавляем сырой текст usage, если вдруг он нужен
                "usage": {"total_tokens": 0}
            }

            return fake_response, elapsed

        except httpx.HTTPStatusError as e:
            logger.error(f"{prefix}HTTP Error: {e.response.status_code}")
            raise
        except Exception as e:
            logger.exception(f"{prefix}Connection Error: {e}")
            raise