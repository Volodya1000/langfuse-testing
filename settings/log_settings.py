from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from settings.infrastructure_settings import ENV_PATH


class LogSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_PATH, extra="ignore")

    level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    to_file: bool = Field(default=False, validation_alias="LOG_TO_FILE")
    file_path: str = Field(default="logs/app.log", validation_alias="LOG_FILE_PATH")

    overwrite: bool = Field(default=False, description="Перезаписывать файл при старте")
    rotation_size_mb: int = Field(default=10, description="Размер файла в МБ до ротации")
    backup_count: int = Field(default=5, description="Сколько старых файлов хранить")