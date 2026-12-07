from dataclasses import dataclass
from enum import StrEnum


class SearchStrategy(StrEnum):
    GLOBAL = "global"
    LOCAL_PPR = "local_ppr"


@dataclass(frozen=True)
class TestingScenario:
    name: str
    description: str
    search_mode: SearchStrategy | None = None


SCENARIO_REGISTRY = {
    "openwebui": TestingScenario("openwebui", "Open WebUI retrieval baseline"),
    "global": TestingScenario("global", "GraphRAG global", SearchStrategy.GLOBAL),
    "local_ppr": TestingScenario("local_ppr", "GraphRAG local PPR", SearchStrategy.LOCAL_PPR),
}
