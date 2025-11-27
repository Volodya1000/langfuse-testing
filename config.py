import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from pydantic import BaseModel, Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PATH = Path(__file__).parent / ".env"


# --- 1. Определение структуры Сценария ---
class TestingScenario(BaseModel):
    """Описание того, что меняется от теста к тесту"""
    description: str = "Описание сценария"
    dataset_name: str
    openwebui_model: str
    ollama_model: str = "deepseek-r1:8b"
    system_prompt: str = """Отвечай только фактом из текста, максимально кратко (1–5 слов или одно короткое предложение).
Никаких пояснений, рассуждений, перефразирования или лишних слов.
Формулировка ответа должна точно совпадать с документом."""

    @computed_field
    @property
    def safe_description(self) -> str:
        """
        Превращает описание в строку, пригодную для использования в имени (slug).
        Пример: "Базовый тест (локально)" -> "bazoviy_test_lokalno" (если бы была транслитерация)
        Здесь: "Базовый_тест_локально"
        """
        # 1. Приводим к нижнему регистру
        text = self.description.lower()
        # 2. Заменяем все не-буквы и не-цифры на пробелы, затем пробелы на подчеркивания
        # Оставляем кириллицу, латиницу и цифры
        text = re.sub(r'[^\w\s-]', '', text)
        text = re.sub(r'[-\s]+', '_', text).strip('-_')
        # 3. Обрезаем, если слишком длинное (макс 30 символов)
        return text[:30]


# --- 2. Реестр Сценариев ---
SCENARIO_REGISTRY: Dict[str, TestingScenario] = {

    "base": TestingScenario(
        description="Базовый тест",
        dataset_name="simple_questions_for_each_document",
        openwebui_model="gtotestmodel",
        ollama_model="saiga_llama3_8b:latest"
    ),

    "test_weaviate_rag_pipeline": TestingScenario(
        description="Тест Weaviate RAG",
        dataset_name="simple_questions_for_each_document",
        openwebui_model="weaviate_rag_json",
        ollama_model="saiga_llama3_8b:latest"
    ),
}


# --- 3. Настройки Инфраструктуры ---
class LogSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")
    level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    to_file: bool = Field(default=False, validation_alias="LOG_TO_FILE")


class InfrastructureSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")

    base_host: str = Field(default="localhost", validation_alias="BASE_HOST")

    # Langfuse
    langfuse_public_key: Optional[str] = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: Optional[str] = Field(default=None, validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_port: Optional[str] = Field(default=None, validation_alias="LANGFUSE_PORT")

    # OpenWebUI & Ollama
    openwebui_token: Optional[str] = Field(default=None, validation_alias="OPENWEBUI_TOKEN")
    ollama_api_key: Optional[str] = Field(default=None, validation_alias="OLLAMA_API_KEY")
    ollama_url: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_URL")

    # Embeddings
    emb_model: str = Field(default="ai-forever/FRIDA", validation_alias="EMB_MODEL")
    emb_device: str = Field(default="cpu", validation_alias="EMB_DEVICE")

    concurrency_limit: int = Field(default=1, validation_alias="CONCURRENCY_LIMIT")

    @computed_field
    @property
    def langfuse_host(self) -> str:
        port = f":{self.langfuse_port}" if self.langfuse_port else ""
        return f"http://{self.base_host}{port}"

    @computed_field
    @property
    def openwebui_url(self) -> str:
        return f"http://{self.base_host}:3003/api/chat/completions"


# --- 4. Главный класс настроек ---
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")

    scenario_name: str = Field(default="test_weaviate_rag_pipeline", validation_alias="SCENARIO")
    log: LogSettings = Field(default_factory=LogSettings)
    infra: InfrastructureSettings = Field(default_factory=InfrastructureSettings)

    @computed_field
    @property
    def current(self) -> TestingScenario:
        if self.scenario_name not in SCENARIO_REGISTRY:
            valid_keys = ", ".join(SCENARIO_REGISTRY.keys())
            raise ValueError(f"Сценарий '{self.scenario_name}' не найден. Доступны: {valid_keys}")
        return SCENARIO_REGISTRY[self.scenario_name]

    @property
    def generated_run_name(self) -> str:
        """
        Генерирует имя запуска, включающее:
        1. Имя модели OpenWebUI
        2. Безопасное описание
        3. Дату и время
        """
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

        # Собираем части имени
        parts = [
            self.scenario_name,  # Имя ключа сценария (weaviate)
            self.current.openwebui_model,  # Имя модели (weaviate_rag)
            self.current.safe_description,  # Описание (test_weaviate_rag)
            timestamp  # Время
        ]

        # Соединяем через двойное подчеркивание для читаемости
        return "__".join(parts)


settings = Settings()