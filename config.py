import os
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
    ollama_model: str = "deepseek-r1:8b"  # Модель для метрик (Ragas)
    # Промпт теперь часть сценария
    system_prompt: str = """Отвечай только фактом из текста, максимально кратко (1–5 слов или одно короткое предложение).
Никаких пояснений, рассуждений, перефразирования или лишних слов.
Формулировка ответа должна точно совпадать с документом."""


# --- 2. Реестр Сценариев (Добавляйте свои сюда) ---
SCENARIO_REGISTRY: Dict[str, TestingScenario] = {

    "base": TestingScenario(
        description="Базовый тест (локально)",
        dataset_name="simple_questions_for_each_document",
        openwebui_model="gtotestmodel",
        ollama_model="saiga_llama3_8b:latest"
    ),

    "base": TestingScenario(
        description="тест weaviate rag",
        dataset_name="simple_questions_for_each_document",
        openwebui_model="weaviate_rag",
        ollama_model="saiga_llama3_8b:latest"
    ),
}


# --- 3. Настройки Инфраструктуры ---
class LogSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")
    level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    to_file: bool = Field(default=False, validation_alias="LOG_TO_FILE")


class InfrastructureSettings(BaseSettings):
    """Настройки хостов, портов и ключей"""
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")

    base_host: str = Field(default="localhost", validation_alias="BASE_HOST")

    langfuse_public_key: Optional[str] = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: Optional[str] = Field(default=None, validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_port: Optional[str] = Field(default=None, validation_alias="LANGFUSE_PORT")

    openwebui_token: Optional[str] = Field(default=None, validation_alias="OPENWEBUI_TOKEN")

    ollama_api_key: Optional[str] = Field(default=None, validation_alias="OLLAMA_API_KEY")
    ollama_url: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_URL")

    emb_model: str = Field(default="ai-forever/FRIDA", validation_alias="EMB_MODEL")
    emb_device: str = Field(default="cpu", validation_alias="EMB_DEVICE")

    # Лимит одновременных запросов (чтобы не убить локальную Ollama)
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

    # Имя активного сценария. Меняется тут или в .env через SCENARIO=...
    scenario_name: str = Field(default="base", validation_alias="SCENARIO")

    log: LogSettings = Field(default_factory=LogSettings)
    infra: InfrastructureSettings = Field(default_factory=InfrastructureSettings)

    @computed_field
    @property
    def current(self) -> TestingScenario:
        if self.scenario_name not in SCENARIO_REGISTRY:
            valid_keys = ", ".join(SCENARIO_REGISTRY.keys())
            raise ValueError(f"Сценарий '{self.scenario_name}' не найден. Доступны: {valid_keys}")
        return SCENARIO_REGISTRY[self.scenario_name]


settings = Settings()