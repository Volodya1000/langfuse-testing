from pathlib import Path
from typing import Optional
from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PATH = Path(__file__).parent.parent / ".env"


class InfrastructureSettings(BaseSettings):
    """Настройки хостов, портов и ключей"""
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")

    base_host: str = Field(default="localhost", validation_alias="BASE_HOST")

    # Langfuse
    langfuse_public_key: Optional[str] = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: Optional[str] = Field(default=None, validation_alias="LANGFUSE_SECRET_KEY")

    # 1. Добавляем порт (он нужен для вычисления)
    langfuse_port: Optional[int] = Field(default=3000, validation_alias="LANGFUSE_PORT")

    # 2. УДАЛЯЕМ старое поле langfuse_host = Field(...), чтобы не было конфликта имен!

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
    def openwebui_url(self) -> str:
        return f"http://{self.base_host}:3003/api/chat/completions"

    # 3. Теперь создаем вычисляемое поле с тем же именем
    @computed_field
    @property
    def langfuse_host(self) -> str:
        # Если порт есть, добавляем двоеточие, иначе пустая строка
        port_suffix = f":{self.langfuse_port}" if self.langfuse_port else ""
        return f"http://{self.base_host}{port_suffix}"