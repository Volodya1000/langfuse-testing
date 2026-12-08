from settings.infrastructure_settings import InfrastructureSettings
from settings.scenarios import SearchStrategy


def graph_rag_payload(settings: InfrastructureSettings, search_mode: SearchStrategy, messages: list[dict]) -> dict:
    return {
        "model": settings.graph_rag_model_id,
        "messages": messages,
        "search_mode": search_mode.value,
        "temperature": 0.0,
        "top_k": settings.graph_rag_top_k,
    }
