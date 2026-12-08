from pathlib import Path
from typing import Literal

from pydantic import Field

from .infrastructure_settings import InfrastructureSettings, NonEmpty
from .log_settings import LogSettings


class Settings(InfrastructureSettings):
    scenario: NonEmpty = "global"
    dataset_source: Literal["csv", "langfuse"] = "csv"
    dataset_csv: Path = Path("data/full_test.csv")
    dataset_name: NonEmpty = "graph_rag_testing"
    results_dir: Path = Path("results")
    system_prompt: NonEmpty = "Отвечай фактами, кратко."
    log: LogSettings = Field(default_factory=LogSettings, exclude=True)
