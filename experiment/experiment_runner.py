import asyncio
from collections.abc import Awaitable, Callable
from time import perf_counter

from experiment.results import QuestionResult
from metrics.async_metric_runner import MetricScore, error_text, score_sample_with_metrics
from settings.logger_config import logger
from utils.context_extrcation import extract_retrieved_contexts
from utils.dataset_utils import Question


class ExperimentRunner:
    def __init__(
        self,
        *,
        ask: Callable[[str], Awaitable[tuple[dict, float]]],
        graph_rag: bool,
        make_sample: Callable[..., object],
        metrics: dict,
        concurrency: int,
        metric_timeout: float,
    ):
        self.ask = ask
        self.graph_rag = graph_rag
        self.make_sample = make_sample
        self.metrics = metrics
        self.concurrency = concurrency
        self.metric_timeout = metric_timeout
        self.metric_names = tuple(metrics)

    async def process(self, question: Question) -> QuestionResult:
        started = perf_counter()
        result = QuestionResult(question)
        try:
            response, result.response_seconds = await self.ask(question.input)
            choice = response["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Target returned an empty or non-text answer")
            result.answer = text
            result.target_model = response.get("model")
            result.generation_model = response.get("generation_model")
            result.finish_reason = choice.get("finish_reason")
            try:
                result.retrieved_contexts = extract_retrieved_contexts(response, graph_rag=self.graph_rag)
            except ValueError as error:
                result.context_error = str(error)
            if result.finish_reason in {"length", "content_filter"}:
                raise ValueError(f"Target stopped before completion ({result.finish_reason})")
        except Exception as error:
            if result.response_seconds is None:
                result.response_seconds = perf_counter() - started
            result.request_error = error_text(error)
            result.scores = {name: MetricScore(error="Target request failed") for name in self.metric_names}
        else:
            sample = self.make_sample(
                user_input=question.input,
                response=result.answer,
                reference=question.expected_output,
                retrieved_contexts=result.retrieved_contexts,
            )
            result.scores = await score_sample_with_metrics(
                sample, self.metrics, self.metric_timeout, result.context_error
            )
        result.total_seconds = perf_counter() - started
        return result

    async def run(self, questions: list[Question]) -> list[QuestionResult]:
        semaphore = asyncio.Semaphore(self.concurrency)

        async def process_bounded(index, question):
            async with semaphore:
                result = await self.process(question)
                logger.info("%s/%s %s (%s)", index, len(questions), question.id, result.status)
                return result

        return await asyncio.gather(*(process_bounded(index, q) for index, q in enumerate(questions, 1)))
