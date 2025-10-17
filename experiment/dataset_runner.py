from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ValidationError
from ragas import SingleTurnSample
from clients.langfuse_client import langfuse
from clients.openwebui_client import call_openwebui_async
from metrics.async_metric_runner import score_sample_with_metrics
from utils.context_extrcation import extract_retrieved_contexts
from logger_config import logger
from opentelemetry import trace

tracer = trace.get_tracer(__name__)  # создаём tracer


class DatasetItem(BaseModel):
    question: str = Field(..., description="Текст вопроса пользователя")
    expected_output: str = Field(..., description="Ожидаемый эталонный ответ")


def validate_dataset_item(item: Any) -> Optional[DatasetItem]:
    try:
        return DatasetItem(
            question=item.input["question"],
            expected_output=item.expected_output
        )
    except (AttributeError, KeyError, ValidationError) as error:
        logger.warning("❌ Ошибка структуры элемента датасета: %s", error)
        return None


# Синхронные адаптеры для асинхронных функций
def call_openwebui_sync(question: str, system_prompt: str):
    """Синхронный вызов асинхронного call_openwebui_async"""
    import asyncio
    return asyncio.run(call_openwebui_async(question, system_prompt))


def score_sample_with_metrics_sync(sample: SingleTurnSample, metrics_list: List):
    """Синхронный вызов асинхронного score_sample_with_metrics"""
    import asyncio
    return asyncio.run(score_sample_with_metrics(sample, metrics_list))

def filter_active_items(items: List[Any]) -> List[Any]:
    """
    Фильтрует активные элементы из списка, пропуская архивированные.
    
    """
    logger.debug("Полная структура first_item: %s", items[0].__dict__)
    active_items = []
    for item in items:
        if getattr(item, "status", "ACTIVE") == "ARCHIVED":
            logger.debug("Пропускаем архивированный элемент: %s", getattr(item, "id", None))
            continue
        active_items.append(item)
    return active_items

def run_experiment(
    experiment_name: str,
    system_prompt: str,
    metrics: List[Any],
    dataset_name: str,
    max_workers: int = 1  # параметр оставлен для совместимости
) -> None:
    logger.info("=== Эксперимент '%s' ===", experiment_name)
    dataset = langfuse.get_dataset(dataset_name)
    
    if not dataset.items:
        logger.warning("Датасет пустой: %s", dataset_name)
        return
    
    active_items = filter_active_items(dataset.items)

    if not active_items:
        logger.warning("В датасете нет активных эллементов: %s", dataset_name)
        return

    for item in active_items:
        with item.run(run_name=experiment_name) as root_span:
            dataset_item = validate_dataset_item(item)
            if not dataset_item:
                continue

            try:
                response = call_openwebui_sync(dataset_item.question, system_prompt) # вызываем OpenWebUI синхронно через адаптер
            except Exception as e:
                logger.error(
                    "Ошибка при вызове LLM для вопроса '%s': %s",
                    dataset_item.question, e
                )
                continue

            completion_text = response["choices"][0]["message"]["content"].strip()
            langfuse.update_current_trace(input=dataset_item.question, output=completion_text)
            logger.info("Ответ OpenWebUI: %s", completion_text)

            retrieved_contexts = extract_retrieved_contexts(response)
            sample = SingleTurnSample(
                user_input=dataset_item.question,
                response=completion_text,
                retrieved_contexts=retrieved_contexts,
                reference=dataset_item.expected_output
            )

            try:
                scores = score_sample_with_metrics_sync(sample, metrics)
            except Exception as e:
                logger.exception(
                    "Ошибка при вычислении метрик для вопроса '%s': %s",
                    dataset_item.question, e
                )
                continue

            for mname, mval in scores.items():
                if mval is not None:
                    root_span.score_trace(name=mname, value=mval)

            logger.info(
                "Item question=%s -> scores=%s",
                dataset_item.question,
                scores
            )

    logger.info("Эксперимент '%s' завершён.", experiment_name)
