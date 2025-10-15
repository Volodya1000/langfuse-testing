import asyncio
from logger_config import logger

async def score_sample_with_metrics(sample, metrics, semaphore=None):
    if semaphore is None:
        semaphore = asyncio.Semaphore(16)
    results = {}

    async def _score(metric):
        async with semaphore:
            try:
                score = await metric.single_turn_ascore(sample)
                return metric.__class__.__name__, float(score) if score else None
            except Exception as e:
                logger.exception("Ошибка в метрике %s: %s", metric.__class__.__name__, e)
                return metric.__class__.__name__, None

    for coro in asyncio.as_completed([_score(m) for m in metrics]):
        mname, mval = await coro
        results[mname] = mval

    return results
