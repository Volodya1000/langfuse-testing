import json

from settings.infrastructure_settings import InfrastructureSettings


def openwebui_payload(settings: InfrastructureSettings, messages: list[dict]) -> dict:
    if not settings.openwebui_model_id.strip():
        raise ValueError("OPENWEBUI_MODEL_ID is required for the openwebui scenario")
    body = settings.openwebui_body_json
    if {"model", "messages", "stream", "chat_id", "session_id"} & body.keys():
        raise ValueError("OPENWEBUI_BODY_JSON cannot set model, messages, stream, chat_id or session_id")
    if settings.openwebui_knowledge_id and "files" in body:
        raise ValueError("Use OPENWEBUI_KNOWLEDGE_ID or OPENWEBUI_BODY_JSON files")
    if "files" in body and not isinstance(body["files"], list):
        raise ValueError("OPENWEBUI_BODY_JSON files must be a JSON array")
    params = body.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("OPENWEBUI_BODY_JSON params must be a JSON object")
    payload = {
        **body,
        "model": settings.openwebui_model_id.strip(),
        "messages": messages,
        "params": {"function_calling": "legacy", **params},
        "temperature": 0.0,
        "stream": False,
    }
    if settings.openwebui_knowledge_id:
        payload["files"] = [{"type": "collection", "id": settings.openwebui_knowledge_id}]
    return payload


def parse_openwebui_stream(data: str) -> dict:
    answer = []
    sources = []
    saw_sources = False
    model = None
    finish_reason = None
    for line in data.splitlines():
        content = line.removeprefix("data:").strip()
        if not content or content == "[DONE]" or line.startswith(("event:", "id:", "retry:", ":")):
            continue
        chunk = json.loads(content)
        if chunk.get("error"):
            raise ValueError("Open WebUI returned an error event")
        if "sources" in chunk:
            if not isinstance(chunk["sources"], list):
                raise ValueError("Open WebUI sources must be a list")
            sources.extend(chunk["sources"])
            saw_sources = True
        model = chunk.get("model") or model
        if chunk.get("choices"):
            choice = chunk["choices"][0]
            finish_reason = choice.get("finish_reason") or finish_reason
            message = choice.get("delta") or choice.get("message") or {}
            answer.append(message.get("content") or "")
    result = {"choices": [{"message": {"content": "".join(answer)}, "finish_reason": finish_reason}], "model": model}
    if saw_sources:
        result["sources"] = sources
    return result
