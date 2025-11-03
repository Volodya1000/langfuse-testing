from ragas.metrics import (
    Faithfulness,
    ContextRecall,
    ContextPrecision,
    ResponseRelevancy,
    AnswerRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    AnswerCorrectness,
    AnswerSimilarity,
    FactualCorrectness
)
from ragas.run_config import RunConfig
from ragas.metrics.base import MetricWithLLM, MetricWithEmbeddings

from logger_config import logger

def init_ragas_metrics(metrics, llm, embeddings):
    run_config = RunConfig()
    for metric in metrics:
        try:
            if isinstance(metric, MetricWithLLM):
                metric.llm = llm
            if isinstance(metric, MetricWithEmbeddings):
                metric.embeddings = embeddings
            metric.init(run_config)
        except Exception as e:
            logger.exception("Ошибка инициализации метрики %s: %s", metric.__class__.__name__, e)

def get_default_metrics():
    metrics = [
        Faithfulness(),
        ContextRecall(),
        ContextPrecision(),
        ResponseRelevancy(),
        AnswerRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        AnswerCorrectness(),
        AnswerSimilarity(),
        FactualCorrectness()
    ]
    return metrics
