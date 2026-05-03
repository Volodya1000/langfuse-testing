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
    langfuse_port: Optional[int] = Field(default=3000, validation_alias="LANGFUSE_PORT")

    # OpenWebUI & Ollama
    openwebui_token: Optional[str] = Field(default=None, validation_alias="OPENWEBUI_TOKEN")

    openwebui_port: int = Field(default=3000, validation_alias="OPENWEBUI_PORT")

    # Ключ может быть None (для локальной работы) или строкой (для облака)
    ollama_api_key: Optional[str] = Field(default=None, validation_alias="OLLAMA_API_KEY")

    # URL по умолчанию (локальный), но может быть переопределен в .env
    ollama_url: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_URL")

    # Embeddings
    emb_model: str = Field(default="ai-forever/FRIDA", validation_alias="EMB_MODEL")
    emb_device: str = Field(default="cpu", validation_alias="EMB_DEVICE")

    concurrency_limit: int = Field(default=1, validation_alias="CONCURRENCY_LIMIT")

    @computed_field
    @property
    def openwebui_url(self) -> str:
        return f"http://{self.base_host}:{self.openwebui_port}/api/chat/completions"

    @computed_field
    @property
    def langfuse_host(self) -> str:
        port_suffix = f":{self.langfuse_port}" if self.langfuse_port else ""
        return f"http://{self.base_host}{port_suffix}"