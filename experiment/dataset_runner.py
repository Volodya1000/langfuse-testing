import asyncio
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ValidationError, Field
from ragas import SingleTurnSample
from clients.langfuse_client import langfuse
from clients.openwebui_client import call_openwebui_async
from metrics.async_metric_runner import score_sample_with_metrics
from utils.context_extrcation import extract_retrieved_contexts
from logger_config import get_logger 

logger = get_logger(__name__)


class DatasetItem(BaseModel):
    """Модель элемента датасета."""
    question: str = Field(..., description="Текст вопроса пользователя")
    expected_output: str = Field(..., description="Ожидаемый эталонный ответ")


def validate_dataset_item(item: Any) -> Optional[DatasetItem]:
    try:
        return DatasetItem(
            question=item.input["question"],
            expected_output=getattr(item, "expected_output")
        )
    except (AttributeError, KeyError, ValidationError) as error:
        logger.warning("❌ Ошибка структуры элемента датасета: %s", error)
        return None


async def run_experiment_async(
    experiment_name: str,
    system_prompt: str,
    metrics: List[Any],
    dataset_name: str,
    max_workers: int = 8
) -> None:
    logger.info("=== Эксперимент %s ===", experiment_name)
    dataset = langfuse.get_dataset(dataset_name)

    if not getattr(dataset, "items", None):
        logger.warning("⚠️ Пустой датасет: %s", dataset_name)
        return

    semaphore = asyncio.Semaphore(max_workers)

    async def process_item(item: Any) -> None:
        async with semaphore:
            with item.run(run_name=experiment_name) as trace:
                dataset_item = validate_dataset_item(item)
                if not dataset_item:
                    return

                response: Dict[str, Any] = await call_openwebui_async(
                    dataset_item.question,
                    system_prompt
                )
                completion_text: str = response["choices"][0]["message"]["content"]

                langfuse.update_current_trace(
                    input=dataset_item.question,
                    output=completion_text
                )
              
                logger.info("Ответ OpenWebUI: %s", completion_text)
                logger.debug("📄 Полный ответ: %s", response)

                retrieved_contexts = extract_retrieved_contexts(response)

                sample = SingleTurnSample(
                    user_input=dataset_item.question,
                    response=completion_text,
                    retrieved_contexts=retrieved_contexts,
                    reference=dataset_item.expected_output
                )

                metric_scores: Dict[str, Optional[float]] = await score_sample_with_metrics(sample, metrics)
                for metric_name, value in metric_scores.items():
                    if value is not None:
                        trace.score_trace(name=metric_name, value=value)

                logger.info("✅ Вопрос=%s | Метрики=%s", dataset_item.question, metric_scores)

    await asyncio.gather(*(process_item(i) for i in dataset.items))
    logger.info("🎯 Эксперимент завершён: %s", experiment_name)
