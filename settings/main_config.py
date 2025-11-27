from datetime import datetime
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .infrastructure_settings import InfrastructureSettings, LogSettings, ENV_PATH
from .scenarios import SCENARIO_REGISTRY, TestingScenario


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")

    # --- ИСПРАВЛЕНИЕ: Убрали нижнее подчеркивание в начале имени ---
    # Это поле читает значение SCENARIO из .env файла
    default_scenario_name: str = Field(default="base", validation_alias="SCENARIO")

    # Внутренняя переменная для активного ключа (хранит текущий выбор)
    active_scenario_key: str = Field(default="base", exclude=True)

    log: LogSettings = Field(default_factory=LogSettings)
    infra: InfrastructureSettings = Field(default_factory=InfrastructureSettings)

    def model_post_init(self, __context):
        """
        Этот метод запускается сразу после инициализации настроек.
        Мы берем значение из .env (default_scenario_name) и делаем его активным,
        если такой сценарий существует.
        """
        if self.default_scenario_name in SCENARIO_REGISTRY:
            self.active_scenario_key = self.default_scenario_name
        else:
            # Если в .env написали ерунду, сбрасываем на base, чтобы не падало сразу,
            # ошибка вылетит, только если мы попытаемся использовать settings.current
            self.active_scenario_key = "base"

    def set_scenario(self, key: str):
        """
        Ручное переключение сценария из кода (main.py).
        Сразу проверяет, есть ли такой ключ в реестре.
        """
        if key not in SCENARIO_REGISTRY:
            # Формируем красивый список доступных сценариев для вывода ошибки
            valid_keys = "\n".join([f" - {k}" for k in SCENARIO_REGISTRY.keys()])
            raise ValueError(
                f"\n❌ ОШИБКА КОНФИГУРАЦИИ:\n"
                f"Сценарий '{key}' не найден в settings/scenarios.py\n"
                f"Доступные варианты:\n{valid_keys}"
            )
        self.active_scenario_key = key

    @property
    def current(self) -> TestingScenario:
        """Возвращает объект настроек для текущего активного сценария"""
        return SCENARIO_REGISTRY[self.active_scenario_key]

    @property
    def generated_run_name(self) -> str:
        scen = self.current

        parts = [
            scen.openwebui_model,  # Модель из конфига
            scen.safe_description  # Очищенное описание
        ]

        return "__".join(parts)


settings = Settings()