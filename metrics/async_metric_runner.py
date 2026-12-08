import asyncio
import math
from dataclasses import dataclass
from time import perf_counter

import httpx

CONTEXT_METRICS = {"ContextPrecision", "ContextRecall", "Faithfulness"}


@dataclass
class MetricScore:
    value: float | None = None
    error: str | None = None
    seconds: float | None = None


def error_text(error: Exception) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    message = str(error)
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


async def score_sample_with_metrics(sample, metrics, timeout: float, context_error: str | None):
    scores = {}
    for name, metric in metrics.items():
        if context_error and name in CONTEXT_METRICS:
            scores[name] = MetricScore(error=context_error)
            continue
        started = perf_counter()
        try:
            score = float(await asyncio.wait_for(metric.single_turn_ascore(sample), timeout=timeout))
            if not math.isfinite(score):
                raise ValueError("metric returned a non-finite score")
            scores[name] = MetricScore(value=score, seconds=perf_counter() - started)
        except TimeoutError:
            scores[name] = MetricScore(error=f"Metric timed out after {timeout:g}s", seconds=perf_counter() - started)
        except Exception as error:
            scores[name] = MetricScore(error=error_text(error), seconds=perf_counter() - started)
    return scores
