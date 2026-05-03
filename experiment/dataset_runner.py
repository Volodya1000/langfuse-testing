import asyncio
from typing import List, Any
from ragas import SingleTurnSample

from clients.langfuse_client import langfuse
from clients.openwebui_client import call_openwebui_async
from metrics.async_metric_runner import score_sample_with_metrics
from settings import settings
from utils.context_extrcation import extract_retrieved_contexts
from utils.dataset_utils import filter_active_items, validate_dataset_item
from settings.logger_config import logger
async def task(item, system_prompt: str, metrics: List[Any]):
    short_id = f"[Item {item.id[:8] if getattr(item, 'id', None) else 'unknown'}]"

    logger.info(f"{short_id} ▶ ЗАПУСК. Вопрос: '{item.input}'")

    if not validate_dataset_item(item):
        logger.warning(f"{short_id} ⚠️ Пропущен")
        return None

    try:
        response_data, response_time = await call_openwebui_async(
            item.input, system_prompt, log_prefix=short_id
        )

        completion_text = response_data["choices"][0]["message"]["content"].strip()

        logger.info(f"{short_id} 💬 ОТВЕТ: '{completion_text[:250]}...'")
        logger.info(f"{short_id} ЭТАЛОННЫЙ ОТВЕТ: '{item.expected_output}'")

        # Ragas
        sample = SingleTurnSample(
            user_input=item.input,
            response=completion_text,
            retrieved_contexts=extract_retrieved_contexts(response_data, log_prefix=short_id),
            reference=str(item.expected_output)
        )

        scores = await score_sample_with_metrics(sample, metrics, log_prefix=short_id)

        # === ИСПРАВЛЕНИЕ 1: Правильное получение trace_id ===
        # Теперь run_experiment автоматически создает контекст трейса,
        # из которого мы можем извлечь ID.
        current_trace_id = langfuse.get_current_trace_id()

        for metric_name, value in scores.items():
            if value is not None:
                if current_trace_id:
                    langfuse.create_score(
                        name=metric_name,
                        value=float(value),
                        trace_id=current_trace_id,
                        comment=f"Experiment: {metric_name}"
                    )
                else:
                    logger.warning(f"{short_id} ⚠️ Не удалось получить trace_id, оценка не сохранена.")

        logger.info(f"{short_id} ✅ Метрики сохранены: { {k: round(float(v),4) for k,v in scores.items() if v is not None} }")

        # === ИСПРАВЛЕНИЕ 2: Возвращаем ответ для сохранения в Output ===
        # Метод run_experiment автоматически запишет то, что возвращает функция,
        # в поле output созданного trace.
        return completion_text

    except Exception as e:
        logger.error(f"{short_id} ❌ Ошибка: {e}", exc_info=True)
        return str(e)

async def run_experiment_async(
    experiment_name: str,
    system_prompt: str,
    metrics: List[Any],
    dataset_name: str
):
    logger.info("=== Запуск эксперимента '%s' ===", experiment_name)

    try:
        dataset = langfuse.get_dataset(dataset_name)
    except Exception as e:
        logger.error(f"Не удалось получить датасет: {e}")
        return

    active_items = filter_active_items(dataset.items)
    logger.info("Всего: %d | Активных: %d", len(dataset.items), len(active_items))

    # Создаём task с замыканием параметров
    async def wrapped_task(item):
        return await task(item, system_prompt, metrics)

    result = dataset.run_experiment(
        name=experiment_name,
        description="Тест alpha graphrag",
        task=wrapped_task,          # передаём wrapped функцию
    )

    logger.info("Эксперимент завершён: %s", result)
    await asyncio.sleep(1.5)