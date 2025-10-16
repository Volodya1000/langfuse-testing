from typing import Any, Dict, List
from logger_config import get_logger

logger = get_logger(__name__)

def log_json_full_structure(data: Any, prefix: str = "", max_items: int = 5):
    """
    Полностью рекурсивно логирует JSON:
    - словари: ключи, типы, длины значений (для str, list, dict)
    - списки: длина, типы элементов, первые max_items элементов
    - показывается сколько элементов осталось, если больше max_items
    """
    if isinstance(data, dict):
        keys = list(data.keys())
        for i, k in enumerate(keys[:max_items]):
            v = data[k]
            summary = f"{prefix}{k}: {type(v).__name__}"
            if isinstance(v, (str, list, dict)):
                summary += f" (len={len(v)})"
            logger.debug(summary)

            # Рекурсивно для вложенных словарей/списков
            if isinstance(v, (dict, list)):
                log_json_full_structure(v, prefix=prefix + "  ", max_items=max_items)

        if len(keys) > max_items:
            logger.debug(f"{prefix}... (+{len(keys) - max_items} more keys)")

    elif isinstance(data, list):
        logger.debug(f"{prefix}List of length {len(data)} (first {min(len(data), max_items)} items):")
        for i, item in enumerate(data[:max_items]):
            summary = f"{prefix}[{i}]: {type(item).__name__}"
            if isinstance(item, (str, list, dict)):
                summary += f" (len={len(item)})"
            logger.debug(summary)

            if isinstance(item, (dict, list)):
                log_json_full_structure(item, prefix=prefix + "  ", max_items=max_items)

        if len(data) > max_items:
            logger.debug(f"{prefix}... (+{len(data) - max_items} more items)")

    else:
        logger.debug(f"{prefix}Value type: {type(data).__name__}, repr: {str(data)[:50]}")

def extract_retrieved_contexts(response: Dict[str, Any]) -> List[str]:
    logger.debug("Структура response:")
    log_json_full_structure(response, max_items=5)

    if not response:
        logger.warning("Словарь ответа OpenWebUI пуст.")
        return []

    sources = response.get("sources", [])
    if not sources:
        logger.warning("⚠️ Ключ 'sources' отсутствует или пуст.")
        return []

    first_source = sources[0]

    # Берем документы из first_source
    retrieved_documents = first_source.get("document", [])
    if not retrieved_documents:
        logger.warning("⚠️ Ключ 'document' отсутствует или пуст в sources[0].")
        return []

    contexts: List[str] = []

    for doc in retrieved_documents:
        if isinstance(doc, str):
            contexts.append(doc)
        elif isinstance(doc, dict):
            content = doc.get('page_content')
            if content:
                contexts.append(str(content))
            else:
                logger.warning("Не найден ключ с содержимым в объекте документа:")
                log_json_full_structure(doc, max_items=5)
        else:
            logger.warning("Не удалось обработать элемент документа с непредвиденным типом:")
            log_json_full_structure(doc, max_items=5)

    logger.debug("Получен контекст (кол-во фрагментов): %d", len(contexts))
    return contexts
