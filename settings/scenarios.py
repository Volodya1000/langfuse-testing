import re
from typing import Dict, Optional
from pydantic import BaseModel, computed_field


class TestingScenario(BaseModel):
    description: str
    dataset_name: str
    openwebui_model: str
    ollama_model: str = "deepseek-r1:8b"

    # Позволяет сценарию переопределить адрес Ollama.
    # Если None — будет использоваться глобальный URL из настроек.
    ollama_url: Optional[str] = None

    system_prompt: str = "Отвечай фактами, кратко."

    @computed_field
    @property
    def safe_description(self) -> str:
        text = self.description.lower()
        text = re.sub(r'[\s-]+', '_', text)
        text = re.sub(r'[^\w_]', '', text)
        return text.strip('_')[:50]


# --- РЕЕСТР СЦЕНАРИЕВ ---
SCENARIO_REGISTRY: Dict[str, TestingScenario] = {

    "base": TestingScenario(
        description="Тест apha graphrag",
        dataset_name="simple",
        openwebui_model="graphrag_pipeline",
        ollama_model="gpt-oss:120b",
        ollama_url="https://ollama.com"
    ),

    # Локальный сценарий
    "weaviate_local": TestingScenario(
        description="Saiga  для ragas",
        dataset_name="simple_questions_for_each_document",
        openwebui_model="weaviate_rag_json",
        ollama_model="qwen2.5:14b-instruct"
    ),

    # Пример облачного/удаленного сценария
    "weaviate_cloud": TestingScenario(
        description="Облачная модель Qwen",
        dataset_name="simple_questions_for_each_document",
        openwebui_model="weaviate_rag_json",
        ollama_model="gpt-oss:120b",
        ollama_url="https://ollama.com"
    )
}