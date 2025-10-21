from typing import Any, Dict, List, Optional

from langfuse._client.datasets import DatasetItemClient
from ragas import SingleTurnSample
from clients.langfuse_client import langfuse
from clients.openwebui_client import call_openwebui_async
from metrics.async_metric_runner import score_sample_with_metrics
from utils.context_extrcation import extract_retrieved_contexts
from utils.dataset_utils import filter_active_items, validate_dataset_item
from logger_config import logger
from opentelemetry import trace
import asyncio

tracer = trace.get_tracer(__name__)  # создаём tracer

# Синхронные адаптеры для асинхронных функций
def call_open_webui_sync(question: str, system_prompt: str):
    """Синхронный вызов асинхронного call_open webui_async"""
    import asyncio
    return asyncio.run(call_openwebui_async(question, system_prompt))


def score_sample_with_metrics_sync(sample: SingleTurnSample, metrics_list: List):
    """Синхронный вызов асинхронного score_sample_with_metrics"""
    import asyncio
    return asyncio.run(score_sample_with_metrics(sample, metrics_list))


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

    total_items_count = len(dataset.items)
    logger.info("Всего элементов в датасете '%s': %d", dataset_name, total_items_count)

    active_items: List[DatasetItemClient] = filter_active_items(dataset.items)
    active_items_count = len(active_items)
    logger.info("Активных элементов в датасете '%s': %d", dataset_name, active_items_count)


    if not active_items:
        logger.warning("В датасете нет активных эллементов: %s", dataset_name)
        return

    for i, dataset_item in enumerate(active_items, start=1):
        dataset_item: DatasetItemClient

        logger.info( "=" * 100)
        logger.info("🧩 НАЧАЛО ITEM #%d", i)
        logger.info("=" * 100 + "\n")
        with dataset_item.run(run_name=experiment_name) as root_span:
            if not validate_dataset_item(dataset_item):
                continue

            question_text = dataset_item.input.get("question", "")

            try:
                response, response_time = call_open_webui_sync(question_text, system_prompt)
            except Exception as e:
                logger.error(
                    "Ошибка при вызове LLM для вопроса '%s': %s",
                    dataset_item.input, e
                )
                continue

            completion_text = response["choices"][0]["message"]["content"].strip()
            langfuse.update_current_trace(input=question_text, output=completion_text)
            logger.info("Ответ OpenWebUI: %s", completion_text)
            root_span.score_trace(name="open_webui_response_time", value=response_time)

            retrieved_contexts = extract_retrieved_contexts(response)
            sample = SingleTurnSample(
                user_input=question_text,
                response=completion_text,
                retrieved_contexts=retrieved_contexts,
                reference=dataset_item.expected_output
            )

            try:
                scores = score_sample_with_metrics_sync(sample, metrics)
            except Exception as e:
                logger.exception(
                    "Ошибка при вычислении метрик для вопроса '%s': %s",
                    question_text, e
                )
                continue

            for metric_name, metric_value in scores.items():
                if metric_value is not None:
                    root_span.score_trace(name=metric_name, value=metric_value)

            logger.info(
                "Item question=%s -> scores=%s",
                question_text,
                scores
            )
            logger.info("✅ Результаты ITEM #%d", i)
            logger.info("Вопрос: %s", question_text)
            logger.info("Оценки: %s", scores)

            # 🌟 Завершающий разделитель
        logger.info("=" * 100)
        logger.info("🏁 КОНЕЦ ITEM #%d", i)
        logger.info("=" * 100 + "\n")

    logger.info("Эксперимент '%s' завершён.", experiment_name)
