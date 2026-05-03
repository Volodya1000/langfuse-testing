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
    sources = response.get("sources",[])

    if not sources:
        logger.warning(f"{log_prefix} ⚠️ Ключ 'sources' отсутствует или пуст в ответе GraphRAG API.")
        return []

    contexts: List[str] =[]

    for src in sources:
        # Ищем текст чанка в ключах, которые возвращает ваш бэкенд.
        # Замените 'text' на тот ключ, в котором FastAPI реально отдает текст найденного абзаца
        content = src.get("text") or src.get("content") or src.get("page_content")

        if content:
            contexts.append(str(content))
        else:
            logger.warning(f"{log_prefix} ⚠️ В источнике {src.get('filename')} нет ключа с текстом! Ragas получит пустой контекст.")

    logger.debug(f"{log_prefix} Получен контекст (кол-во фрагментов): {len(contexts)}")
    return contexts