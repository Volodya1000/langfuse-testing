import asyncio
import time
from langchain_core.exceptions import OutputParserException
from tenacity import retry, wait_fixed, stop_after_attempt, retry_if_exception_type
from settings.logger_config import logger

@retry(
    wait=wait_fixed(20),
    stop=stop_after_attempt(3),
    retry=retry_if_exception_type(OutputParserException)
)
async def _compute_score_with_retry(metric, sample, timeout_sec):
    """
    Выполняет вычисление метрики с ограничением по времени.
    Если возникнет OutputParserException, tenacity перезапустит эту функцию.
    """
    # Вычисляем score с таймаутом
    score = await asyncio.wait_for(
        metric.single_turn_ascore(sample),
        timeout=timeout_sec
    )

    # Если вернулась корутина (иногда бывает в старых версиях либ), эвейтим её
    if asyncio.iscoroutine(score):
        score = await score

    return score


async def score_sample_with_metrics(sample, metrics, log_prefix: str = ""):
    prefix = f"{log_prefix} " if log_prefix else ""

    async def run_metric_async(metric):
        metric_name = metric.__class__.__name__
        start_time = time.perf_counter()
        METRIC_TIMEOUT_SEC = 360

        try:
            score = await _compute_score_with_retry(metric, sample, METRIC_TIMEOUT_SEC)

            result_value = float(score) if score is not None else None
            duration = time.perf_counter() - start_time

            #log_metric_result(prefix, metric_name, result_value, duration)
            return metric_name, result_value

        except asyncio.TimeoutError:
            # Таймаут обрабатываем отдельно (обычно его не ретраят тем же способом,
            # либо ретрай уже внутри _compute_score_with_retry отработал свое время)
            logger.warning(f"{prefix}[{metric_name}] ⏳ Timeout ({METRIC_TIMEOUT_SEC}s)")
            return metric_name, None

        except OutputParserException:
            # Сюда мы попадем ТОЛЬКО если все 3 попытки (stop_after_attempt(3)) завершились ошибкой
            logger.warning(f"{prefix}[{metric_name}] ⚠️ JSON Parse Error (Failed after retries)")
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
        logger.info(
            f"{prefix}[{metric_name}] Score: {result_value:.4f} (Time: {duration:.2f}s)"
        )