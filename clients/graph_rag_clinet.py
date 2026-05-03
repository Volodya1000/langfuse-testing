import httpx
import time
from typing import Tuple, Dict, Any

async def call_graphrag_async(prompt: str, system_prompt: str, log_prefix: str = "") -> Tuple[Dict[str, Any], float]:
    # Укажите здесь URL вашего FastAPI бэкенда
    url = "http://127.0.0.1:8000/v1/chat/completions"
    payload = {
        "model": "graphrag-hybrid",
        "messages":[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0,
        "top_k": 10
    }

    start_time = time.time()
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()

    return response.json(), time.time() - start_time