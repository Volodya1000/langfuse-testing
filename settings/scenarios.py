import re
from typing import Dict
from pydantic import BaseModel, computed_field


class TestingScenario(BaseModel):
    description: str  # Описание (попадет в имя файла)
    dataset_name: str
    openwebui_model: str  # Имя модели (попадет в имя файла)
    ollama_model: str = "deepseek-r1:8b"
    system_prompt: str = "Отвечай фактами, кратко."

    @computed_field
    @property
    def safe_description(self) -> str:
        """
        Превращает "Тест Weaviate RAG (версия 2)" -> "test_weaviate_rag_versiya_2"
        Или просто убирает спецсимволы и пробелы.
        """
        # 1. В нижний регистр
        text = self.description.lower()
        # 2. Заменяем пробелы и дефисы на нижнее подчеркивание
        text = re.sub(r'[\s-]+', '_', text)
        # 3. Оставляем только буквы (любые языки), цифры и подчеркивания
        text = re.sub(r'[^\w_]', '', text)
        # 4. Убираем лишние подчеркивания по краям и обрезаем длину
        return text.strip('_')[:50]


# --- РЕЕСТР СЦЕНАРИЕВ ---
# Ключ (слева) нужен только для выбора в main.py.
# В имя run пойдут данные внутри (model и description).
SCENARIO_REGISTRY: Dict[str, TestingScenario] = {

    "base": TestingScenario(
        description="Тест стандартного rag owui",
        dataset_name="simple_questions",
        openwebui_model="gtotestmodel",
    ),

    "weaviate": TestingScenario(
        description="после загрузки в weaviate 9 документов",
        dataset_name="simple_questions_for_each_document",
        openwebui_model="weaviate_rag_json",
        ollama_model="saiga_llama3_8b:latest"
    ),
    "weaviate": TestingScenario(
        description="оценщик qwen te 9 документов",
        dataset_name="simple_questions_for_each_document",
        openwebui_model="weaviate_rag_json",
        ollama_model="qwen2.5:14b-instruct"
    ),

    # Пример нового сценария
    "custom": TestingScenario(
        description="Проверка нового промпта",
        dataset_name="marketing_docs",
        openwebui_model="gpt-4o-mini",
    ),
}