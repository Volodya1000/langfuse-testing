import asyncio
from langchain_core.exceptions import OutputParserException
from logger_config import logger


def score_sample_with_metrics(sample, metrics, semaphore=None):
    async def run_metric_async(metric):
        """Асинхронный вызов одной метрики с безопасной обработкой ошибок."""
        metric_name = metric.__class__.__name__
        try:
            logger.info(
                "Вычисляем метрику %s для sample: question='%s', response='%s', retrieved_contexts=%s",
                metric_name,
                sample.user_input,
                sample.response,
                [c[:200] for c in sample.retrieved_contexts],
            )

            # Вызов метрики
            METRIC_TIMEOUT_SEC = 90  # Таймаут для метрики в секундах (1.5 минуты)

            try:
                score = await asyncio.wait_for(
                    metric.single_turn_ascore(sample), timeout=METRIC_TIMEOUT_SEC
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "Метрика %s не успела завершиться за %s секунд", metric_name, METRIC_TIMEOUT_SEC
                )
                return metric_name, None

            # Проверяем — корутина ли это
            if asyncio.iscoroutine(score):
                score = await score

            if score is None or score == 0:
                logger.warning(
                    "Метрика %s вернула None или 0. Sample: question='%s', response='%s', reference='%s', retrieved_contexts=%s",
                    metric_name,
                    sample.user_input,
                    sample.response,
                    sample.reference[:200] if sample.reference else None,
                    [c[:200] for c in sample.retrieved_contexts],
                )

            result_value = float(score) if score is not None else None
            logger.info("Metric %s -> %s", metric_name, result_value)
            return metric_name, result_value

        except OutputParserException as e:
            # Специальный случай: метрика не смогла распарсить JSON-ответ модели
            logger.warning(
                "Метрика %s не смогла распарсить JSON-ответ: %s",
                metric_name,
                e,
            )
            return metric_name, None

        except Exception as e:
            # Все остальные ошибки
            logger.exception("Ошибка в метрике %s: %s", metric_name, e)
            return metric_name, None

    async def run_all_metrics():
        """Асинхронно выполняет все метрики последовательно или параллельно."""
        if semaphore is None:
            # Параллельный запуск всех метрик
            tasks = [run_metric_async(metric) for metric in metrics]
            return await asyncio.gather(*tasks)
        else:
            # Ограничение параллелизма
            async def run_with_semaphore(metric):
                async with semaphore:
                    return await run_metric_async(metric)
            tasks = [run_with_semaphore(metric) for metric in metrics]
            return await asyncio.gather(*tasks)

    # Синхронно вызываем весь асинхронный пайплайн
    metric_results = asyncio.run(run_all_metrics())
    results = dict(metric_results)

    return results
