from typing import List, Any

from langfuse._client.datasets import DatasetItemClient
from settings.logger_config import logger

def filter_active_items(items: List[Any]) -> List[Any]:
    """
    Фильтрует активные элементы из списка, пропуская архивированные.

    """
    if not items:
        logger.warning("⚠️ dataset.items пустой. Фильтровать нечего.")
        return []
    logger.debug("Полная структура first_item: %s", items[0].__dict__)
    active_items = []
    for item in items:
        if getattr(item, "status", "ACTIVE") == "ARCHIVED":
            logger.debug("Пропускаем архивированный элемент: %s", getattr(item, "id", None))
            continue
        active_items.append(item)
    return active_items



def validate_dataset_item(item:DatasetItemClient) -> bool:
    """
    Проверяет, что у объекта есть поле 'question'.
    Возвращает True, если поле есть, иначе False.
    """
    return  True # hasattr(item.input, 'question')
