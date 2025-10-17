import asyncio
from logger_config import get_logger 

logger = get_logger(__name__)

async def score_sample_with_metrics(sample, metrics, semaphore=None):
    if semaphore is None:
        semaphore = asyncio.Semaphore(1)
    results = {}

    async def _score(metric):
        async with semaphore:
            try:
                metric_name = metric.__class__.__name__
       
                logger.info(
                    "Вычисляем метрику %s для sample: question='%s', response='%s', retrieved_contexts=%s",
                    metric_name,
                    sample.user_input,
                    sample.response,
                    [c[:200] for c in sample.retrieved_contexts]  
                )

                try:
                    score = await asyncio.wait_for(metric.single_turn_ascore(sample), timeout=30)
                except asyncio.TimeoutError:
                    logger.warning("Метрика %s зависла и была прервана", metric.__class__.__name__)
                    score = None
                if score is None or score == 0:
                    logger.warning(
                        "Метрика %s вернула None или 0. Sample: question='%s', response='%s', reference='%s', retrieved_contexts=%s",
                        metric_name,
                        sample.user_input,
                        sample.response,
                        sample.reference[:200] if sample.reference else None,
                        [c[:200] for c in sample.retrieved_contexts]
                    )
                return metric.__class__.__name__, float(score) if score else None
            except Exception as e:
                logger.exception("Ошибка в метрике %s: %s", metric.__class__.__name__, e)
                return metric.__class__.__name__, None

    for coro in asyncio.as_completed([_score(m) for m in metrics]):
        mname, mval = await coro
        results[mname] = float(mval) if mval is not None else None
        logger.info("Metric %s -> %s", mname, mval)

    return results
