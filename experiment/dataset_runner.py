import asyncio
from datetime import datetime
from ragas import SingleTurnSample
from clients.langfuse_client import langfuse
from clients.openwebui_client import call_openwebui_async
from metrics.async_metric_runner import score_sample_with_metrics
from logger_config import logger

async def run_experiment_async(experiment_name, system_prompt, metrics, dataset_name, max_workers=8):
    logger.info("=== Эксперимент %s ===", experiment_name)
    dataset = langfuse.get_dataset(dataset_name)

    if not dataset.items:
        logger.warning("Пустой датасет: %s", dataset_name)
        return

    sem = asyncio.Semaphore(max_workers)

    async def _process_item(item):
        async with sem:
            with item.run(run_name=experiment_name) as span:
                question = item.input.get("question")
                expected = getattr(item, "expected_output", "")
                data = await call_openwebui_async(question, system_prompt)
                completion = data["choices"][0]["message"]["content"]

                sample = SingleTurnSample(
                    user_input=question,
                    response=completion,
                    retrieved_contexts=[],
                    reference=expected
                )

                scores = await score_sample_with_metrics(sample, metrics)
                for name, val in scores.items():
                    if val is not None:
                        span.score_trace(name=name, value=val)
                logger.info("Вопрос=%s, метрики=%s", question, scores)

    await asyncio.gather(*[_process_item(i) for i in dataset.items])
    logger.info("Эксперимент завершён: %s", experiment_name)
