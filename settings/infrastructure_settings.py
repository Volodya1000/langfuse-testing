from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, HttpUrl, SecretStr, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class InfrastructureSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_PATH, env_file_encoding="utf-8", extra="ignore",
                                      hide_input_in_errors=True, allow_inf_nan=False)

    graph_rag_url: HttpUrl = HttpUrl("http://localhost:8001/v1/chat/completions")
    graph_rag_token: SecretStr = SecretStr("")
    graph_rag_model_id: NonEmpty = "graphrag-pipeline"
    graph_rag_top_k: int = Field(default=6, ge=1, le=100)

    openwebui_url: HttpUrl = HttpUrl("http://localhost:3000/api/chat/completions")
    openwebui_token: SecretStr = SecretStr("")
    openwebui_model_id: str = ""
    openwebui_knowledge_id: str = ""
    openwebui_body_json: dict[str, Any] = Field(default_factory=dict)

    judge_base_url: HttpUrl = HttpUrl("http://localhost:8000/v1")
    judge_model: NonEmpty = "gemma-4-e4b-it"
    judge_api_key: SecretStr = SecretStr("local-vllm")
    judge_max_tokens: int = Field(default=2048, ge=1)
    judge_extra_body_json: dict[str, Any] = Field(default_factory=lambda: {"chat_template_kwargs": {"enable_thinking": False}})
    emb_model: NonEmpty = "ai-forever/FRIDA"
    emb_revision: str = ""
    emb_device: NonEmpty = "cpu"

    langfuse_host: HttpUrl = HttpUrl("http://localhost:3001")
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_tracing: bool = False

    concurrency_limit: int = Field(default=1, ge=1)
    target_timeout_seconds: float = Field(default=300, gt=0)
    metric_timeout_seconds: float = Field(default=180, gt=0)
