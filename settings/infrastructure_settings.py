from pathlib import Path
from typing import Optional
from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Путь к .env (на один уровень выше папки settings)
ENV_PATH = Path(__file__).parent.parent / ".env"

print("--- ЗАГРУЗКА ИЗМЕНЕННОГО LOGSETTINGS ---")
class LogSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")

    # Уровень логов
    level: str = Field(default="INFO", validation_alias="LOG_LEVEL")

    # --- ДОБАВЬТЕ ЭТИ ДВЕ СТРОКИ ---
    to_file: bool = Field(default=False, validation_alias="LOG_TO_FILE")
    file_path: Optional[str] = Field(default="app.log", validation_alias="LOG_FILE_PATH")

class InfrastructureSettings(BaseSettings):
    """Настройки хостов, портов и ключей"""
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")

    base_host: str = Field(default="localhost", validation_alias="BASE_HOST")

    # Langfuse
    langfuse_public_key: Optional[str] = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: Optional[str] = Field(default=None, validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(default="http://localhost:3000", validation_alias="LANGFUSE_HOST")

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