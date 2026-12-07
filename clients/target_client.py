import json
from time import perf_counter

import httpx

from clients.graph_rag_clinet import graph_rag_payload
from clients.openwebui_client import openwebui_payload, parse_openwebui_stream
from settings import Settings
from settings.scenarios import TestingScenario


async def ask_target(
    http: httpx.AsyncClient, settings: Settings, scenario: TestingScenario, question: str
) -> tuple[dict, float]:
    messages = [
        {"role": "system", "content": settings.system_prompt},
        {"role": "user", "content": question},
    ]
    if scenario.search_mode is None:
        url = settings.openwebui_url
        token = settings.openwebui_token.get_secret_value()
        payload = openwebui_payload(settings, messages)
    else:
        url = settings.graph_rag_url
        token = settings.graph_rag_token.get_secret_value()
        payload = graph_rag_payload(settings, scenario.search_mode, messages)

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    started = perf_counter()
    response = await http.post(str(url), json=payload, headers=headers, timeout=settings.target_timeout_seconds)
    elapsed = perf_counter() - started
    response.raise_for_status()
    try:
        data = response.json()
    except json.JSONDecodeError:
        if scenario.search_mode is not None:
            raise ValueError("GraphRAG returned invalid JSON") from None
        data = parse_openwebui_stream(response.text)
    if not isinstance(data, dict):
        raise ValueError("Target returned a non-object response")
    return data, elapsed
