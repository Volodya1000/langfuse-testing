import asyncio
from typing import List, Any

from langfuse._client.datasets import DatasetItemClient
from ragas import SingleTurnSample

from clients.langfuse_client import langfuse
from clients.openwebui_client import call_openwebui_async
from metrics.async_metric_runner import score_sample_with_metrics
from settings import settings
from utils.context_extrcation import extract_retrieved_contexts
from utils.dataset_utils import filter_active_items, validate_dataset_item
from settings.logger_config import logger


async def process_single_item(
        item: DatasetItemClient,
        index: int,
        experiment_name: str,
        system_prompt: str,
        metrics: List[Any],
        semaphore: asyncio.Semaphore
):
    """
    Обрабатывает один элемент датасета.
    """
    async with semaphore:
        question_text = item.input.get("question", "")

        # 1. Генерируем КОРОТКИЙ идентификатор для всех логов
        # Теперь это просто номер, без текста вопроса
        short_id = f"[Item {index}]"

        # 2. Логируем полный вопрос ТОЛЬКО ОДИН РАЗ при старте
        # Пример: [Item 1] ▶ ЗАПУСК. Вопрос: "Как пройти в библиотеку?..."
        logger.info(f"{short_id} ▶ ЗАПУСК. Вопрос: '{question_text}'")

        with item.run(run_name=experiment_name) as root_span:
            if not validate_dataset_item(item):
                logger.warning(f"{short_id} ⚠️ Пропущен (ошибка валидации)")
                return

            # 1. Вызов LLM
            try:
                # Передаем ТОЛЬКО короткий ID, чтобы логи клиента были чистыми
                # Будет: [Item 1] ⏱ OpenWebUI ответил за...
                response_data, response_time = await call_openwebui_async(
                    question_text,
                    system_prompt,
                    log_prefix=short_id
                )
            except Exception as e:
                logger.error(f"{short_id} ❌ Ошибка LLM: {e}")
                return

            # Извлекаем текст ответа
            try:
                completion_text = response_data["choices"][0]["message"]["content"].strip()
            except (KeyError, IndexError):
                logger.error(f"{short_id} ❌ Некорректный формат ответа JSON: {response_data}")
                return

            # Логируем ответ модели (с коротким префиксом)
            # Пример: [Item 1] 💬 ОТВЕТ: 'Пройдите прямо...'
            preview_response = completion_text.replace("\n", " ")
            logger.info(f"{short_id} 💬 ОТВЕТ: '{preview_response}'")

            logger.info(f"{short_id} ЭТАЛОННЫЙ ОТВЕТ: '{item.expected_output}'")

            # Логируем в Langfuse
            langfuse.update_current_trace(input=question_text, output=completion_text)
            root_span.score_trace(name="open_webui_response_time", value=response_time)

            # 2. Подготовка данных для Ragas
            sample = SingleTurnSample(
                user_input=question_text,
                response=completion_text,
                retrieved_contexts=extract_retrieved_contexts(response_data, log_prefix=short_id),
                reference=item.expected_output
            )

            # 3. Расчет метрик
            try:
                # Передаем короткий ID
                # Будет: [Item 1] [AnswerSimilarity] Score: 0.8...
                scores = await score_sample_with_metrics(sample, metrics, log_prefix=short_id)
            except Exception as e:
                logger.error(f"{short_id} ❌ Ошибка метрик: {e}")
                scores = {}

            # Сохраняем оценки
            for metric_name, metric_value in scores.items():
                if metric_value is not None:
                    root_span.score_trace(name=metric_name, value=metric_value)

            logger.info(f"{short_id} ✅ ГОТОВО. Оценки: {scores}")


async def run_experiment_async(
        experiment_name: str,
        system_prompt: str,
        metrics: List[Any],
        dataset_name: str
) -> None:
    logger.info("=== Запуск эксперимента '%s' ===", experiment_name)

    try:
        dataset = langfuse.get_dataset(dataset_name)
    except Exception as e:
        logger.error(f"Не удалось получить датасет {dataset_name}: {e}")
        return

    active_items = filter_active_items(dataset.items)
    if not active_items:
        logger.warning("Нет активных элементов в датасете.")
        return

    logger.info("Всего элементов: %d. Активных: %d", len(dataset.items), len(active_items))

    sem = asyncio.Semaphore(settings.infra.concurrency_limit)

    tasks = []
    # Нумеруем задачи, чтобы получить [Item 1], [Item 2] и т.д.
    for i, item in enumerate(active_items, start=1):
        tasks.append(
            process_single_item(item, i, experiment_name, system_prompt, metrics, sem)
        )

    await asyncio.gather(*tasks)

    logger.info("Эксперимент '%s' завершён.", experiment_name)