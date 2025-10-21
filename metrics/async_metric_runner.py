import asyncio
from langchain_core.exceptions import OutputParserException
from logger_config import logger
import time

async def score_sample_with_metrics(sample, metrics, semaphore=None):
    """Асинхронная версия вычисления всех метрик для одного sample."""

    async def run_metric_async(metric):
        metric_name = metric.__class__.__name__
        metric_id = f"{metric_name}"
        start_time = time.perf_counter()

        try:
            logger.debug(
                "[%s] Начало вычисления метрики %s для вопроса: '%s'",
                metric_id,
                metric_name,
                sample.user_input,
            )


            METRIC_TIMEOUT_SEC = 360
            # Запуск с таймаутом
            try:
                score = await asyncio.wait_for(
                    metric.single_turn_ascore(sample), timeout=METRIC_TIMEOUT_SEC
                )
                # Проверка, если возвращено корутиной
                if asyncio.iscoroutine(score):
                    score = await score
            except asyncio.TimeoutError:
                logger.warning(
                    "[%s] Метрика %s превысила таймаут (%s сек)",
                    metric_id,
                    metric_name,
                    METRIC_TIMEOUT_SEC,
                )
                return metric_name, None



            result_value = float(score) if score is not None else None
            duration = time.perf_counter() - start_time

            log_metric_result(metric_id, metric_name, result_value, duration, sample)

            return metric_name, result_value

        except OutputParserException as e:
            logger.warning(
                "[%s] Ошибка парсинга JSON в метрике %s: %s",
                metric_id,
                metric_name,
                e,
            )
            return metric_name, None

        except Exception as e:
            logger.exception(
                "[%s] Ошибка в метрике %s: %s",
                metric_id,
                metric_name,
                e,
                exc_info=True,
            )
            return metric_name, None

    async def run_all_metrics():
        """Асинхронно выполняет все метрики (параллельно или с семафором)."""
        if semaphore:
            async def limited(metric):
                async with semaphore:
                    return await run_metric_async(metric)
            tasks = [limited(metric) for metric in metrics]
        else:
            tasks = [run_metric_async(metric) for metric in metrics]

        return await asyncio.gather(*tasks)

    metric_results = await run_all_metrics()
    return dict(metric_results)


def log_metric_result(metric_id, metric_name, result_value, duration, sample):
    """Логирует результат метрики в зависимости от типа значения."""
    ref_snippet = sample.reference[:200] if sample.reference else None

    if result_value is None:
        logger.warning(
            "[%s] Получен ответ от метрики %s: None (за %.2f сек). ",
            metric_id,
            metric_name,
            duration)
    elif result_value == 0:
        logger.info(
            "[%s] Получен ответ от метрики %s: 0 (за %.2f сек). "
            "Sample: question='%s', response='%s', reference='%s'",
            metric_id,
            metric_name,
            duration,
            sample.user_input,
            sample.response,
            ref_snippet,
        )
    else:
        logger.info(
            "[%s] Получен ответ от метрики %s: %.4f (за %.2f сек). "
            "Sample: question='%s', response='%s', reference='%s'",
            metric_id,
            metric_name,
            result_value,
            duration,
            sample.user_input,
            sample.response,
            ref_snippet,
        )

