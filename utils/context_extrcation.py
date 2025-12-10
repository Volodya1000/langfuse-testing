from typing import Any, Dict, List
from settings.logger_config import logger

def log_json_full_structure(data: Any, log_prefix: str = "", indent: str = "", max_items: int = 5):
    """
    Полностью рекурсивно логирует JSON.
    log_prefix: [Item 1]
    indent: отступ для рекурсии
    """
    # Собираем префикс для текущей строки лога
    current_prefix = f"{log_prefix} {indent}" if log_prefix else indent

    if isinstance(data, dict):
        keys = list(data.keys())
        for i, k in enumerate(keys[:max_items]):
            v = data[k]
            summary = f"{current_prefix}{k}: {type(v).__name__}"
            if isinstance(v, (str, list, dict)):
                summary += f" (len={len(v)})"
            logger.debug(summary)

            # Рекурсивно для вложенных словарей/списков
            if isinstance(v, (dict, list)):
                log_json_full_structure(v, log_prefix=log_prefix, indent=indent + "  ", max_items=max_items)

        if len(keys) > max_items:
            logger.debug(f"{current_prefix}... (+{len(keys) - max_items} more keys)")

    elif isinstance(data, list):
        logger.debug(f"{current_prefix}List of length {len(data)} (first {min(len(data), max_items)} items):")
        for i, item in enumerate(data[:max_items]):
            summary = f"{current_prefix}[{i}]: {type(item).__name__}"
            if isinstance(item, (str, list, dict)):
                summary += f" (len={len(item)})"
            logger.debug(summary)

            if isinstance(item, (dict, list)):
                log_json_full_structure(item, log_prefix=log_prefix, indent=indent + "  ", max_items=max_items)

        if len(data) > max_items:
            logger.debug(f"{current_prefix}... (+{len(data) - max_items} more items)")

    else:
        logger.debug(f"{current_prefix}Value type: {type(data).__name__}, repr: {str(data)[:50]}")


def extract_retrieved_contexts(response: Dict[str, Any], log_prefix: str = "") -> List[str]:
    """
    Извлекает контексты.
    log_prefix: Строка вида "[Item 1]" для логов.
    """
    # Для отладки структуры, если нужно (можно закомментировать, если мешает)
    # logger.debug(f"{log_prefix} Структура response:")
    # log_json_full_structure(response, log_prefix=log_prefix, max_items=5)

    if not response:
        logger.warning(f"{log_prefix} ⚠️ Словарь ответа OpenWebUI пуст.")
        return []

    sources = response.get("sources", [])
    if not sources:
        # Это частая ситуация, понизим уровень до DEBUG или INFO, если это не критично
        # или оставим WARNING, если контекст обязателен
        logger.warning(f"{log_prefix} ⚠️ Ключ 'sources' отсутствует или пуст.")
        return []

    first_source = sources[0]

    # Берем документы из first_source
    retrieved_documents = first_source.get("document", [])
    if not retrieved_documents:
        logger.warning(f"{log_prefix} ⚠️ Ключ 'document' отсутствует или пуст в sources[0].")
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
                logger.warning(f"{log_prefix} Не найден ключ с содержимым в объекте документа.")
                log_json_full_structure(doc, log_prefix=log_prefix, max_items=5)
        else:
            logger.warning(f"{log_prefix} Не удалось обработать элемент документа с непредвиденным типом.")
            log_json_full_structure(doc, log_prefix=log_prefix, max_items=5)

    logger.debug(f"{log_prefix} Получен контекст (кол-во фрагментов): {len(contexts)}")
    return contexts