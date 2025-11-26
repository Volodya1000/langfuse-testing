import asyncio
from langchain_core.exceptions import OutputParserException
from logger_config import logger
import time


async def score_sample_with_metrics(sample, metrics, log_prefix: str = ""):
    """
    Асинхронная версия вычисления всех метрик для одного sample.
    log_prefix: Идентификатор элемента для логов.
    """
    prefix = f"{log_prefix} " if log_prefix else ""

    async def run_metric_async(metric):
        metric_name = metric.__class__.__name__
        start_time = time.perf_counter()

        try:
            METRIC_TIMEOUT_SEC = 360

            # logger.debug(f"{prefix}[{metric_name}] Calculating...")

            try:
                score = await asyncio.wait_for(
                    metric.single_turn_ascore(sample), timeout=METRIC_TIMEOUT_SEC
                )
                if asyncio.iscoroutine(score):
                    score = await score
            except asyncio.TimeoutError:
                logger.warning(f"{prefix}[{metric_name}] ⏳ Timeout ({METRIC_TIMEOUT_SEC}s)")
                return metric_name, None

            result_value = float(score) if score is not None else None
            duration = time.perf_counter() - start_time

            log_metric_result(prefix, metric_name, result_value, duration)
            return metric_name, result_value

        except OutputParserException as e:
            logger.warning(f"{prefix}[{metric_name}] ⚠️ JSON Parse Error")
            return metric_name, None
        except Exception as e:
            logger.exception(f"{prefix}[{metric_name}] ❌ Error: {e}")
            return metric_name, None

    # Запускаем все метрики параллельно
    tasks = [run_metric_async(metric) for metric in metrics]
    metric_results = await asyncio.gather(*tasks)

    return dict(metric_results)


def log_metric_result(prefix, metric_name, result_value, duration):
    if result_value is None:
        pass
    else:
        # Теперь лог выглядит так:
        # [Item 5 | Что такое корр...] [AnswerSimilarity] Score: 0.85 (Time: 1.2s)
        logger.info(
            f"{prefix}[{metric_name}] Score: {result_value:.4f} (Time: {duration:.2f}s)"
        )