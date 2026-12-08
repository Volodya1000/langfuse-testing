from contextlib import contextmanager
from typing import Any

from experiment.results import QuestionResult
from settings import Settings
from utils.dataset_utils import Dataset, Question, require_text


@contextmanager
def connect_langfuse(settings: Settings, *, tracing: bool = False):
    from langfuse import Langfuse

    public_key = settings.langfuse_public_key.get_secret_value()
    secret_key = settings.langfuse_secret_key.get_secret_value()
    if not public_key or not secret_key:
        raise ValueError("Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY for Langfuse access")
    client = Langfuse(public_key=public_key, secret_key=secret_key, base_url=str(settings.langfuse_host).rstrip("/"),
                      tracing_enabled=tracing)
    try:
        if not client.auth_check():
            raise RuntimeError("Langfuse authentication check failed")
        yield client
    finally:
        client.shutdown()


def upload_dataset(client, dataset: Dataset) -> None:
    client.create_dataset(name=dataset.name)
    for question in dataset.questions:
        client.create_dataset_item(
            dataset_name=dataset.name,
            id=question.id,
            input=question.input,
            expected_output=question.expected_output,
            status="ACTIVE",
            metadata={"answer_source": question.answer_source, "csv_row": question.csv_row},
        )


def load_langfuse_dataset(client, name: str) -> tuple[Dataset, dict[str, Any]]:
    dataset = client.get_dataset(name)
    questions = []
    items = {}
    for item in dataset.items:
        if item.status == "ARCHIVED":
            continue
        where = f"Langfuse dataset {name}, item {item.id}"
        metadata = item.metadata if isinstance(item.metadata, dict) else {}
        source = metadata.get("answer_source")
        if source is not None:
            source = require_text(source, "answer_source", where)
        row = metadata.get("csv_row")
        questions.append(Question(
            id=item.id,
            input=require_text(item.input, "input", where),
            expected_output=require_text(item.expected_output, "expected_output", where),
            answer_source=source,
            csv_row=row if type(row) is int and row > 1 else None,
        ))
        items[item.id] = item
    if not questions:
        raise ValueError(f"Langfuse dataset {name} has no active questions")
    questions.sort(key=lambda question: (question.csv_row is None, question.csv_row or 0, question.id))
    return Dataset(name, questions, f"langfuse:{name}"), items


def publish_run(client, name: str, scenario: str, rows: list[QuestionResult], items: dict, concurrency: int) -> dict:
    from langfuse.experiment import Evaluation

    by_id = {row.question.id: row for row in rows}
    if items:
        data = [items[row.question.id] for row in rows]
    else:
        data = [{"input": row.question.input, "expected_output": row.question.expected_output,
                 "metadata": {"question_id": row.question.id, "answer_source": row.question.answer_source}} for row in rows]

    scores_by_id = {}
    for row in rows:
        scores = {metric: score.value for metric, score in row.scores.items() if score.value is not None}
        if row.response_seconds is not None and not row.request_error:
            scores["response_seconds"] = row.response_seconds
        scores_by_id[row.question.id] = scores

    def question_id(item) -> str:
        return item["metadata"]["question_id"] if isinstance(item, dict) else item.id

    def task(*, item, **kwargs):
        return by_id[question_id(item)].record()

    def evaluate(*, output, **kwargs):
        return [Evaluation(name=metric, value=value) for metric, value in scores_by_id[output["id"]].items()]

    # v4.5.1 exposes a blocking run_experiment entrypoint. Local evaluation is already complete.
    result = client.run_experiment(name=scenario, run_name=name, data=data, task=task,
                                   evaluators=[evaluate], max_concurrency=concurrency)
    if len(result.item_results) != len(rows):
        raise RuntimeError(f"Langfuse recorded {len(result.item_results)} out of {len(rows)} results")
    seen = set()
    for item_result in result.item_results:
        item_id = question_id(item_result.item)
        if item_id not in by_id or item_id in seen:
            raise RuntimeError(f"Langfuse returned an unexpected or duplicate question ID: {item_id}")
        seen.add(item_id)

        if items and (not item_result.dataset_run_id or item_result.dataset_run_id != result.dataset_run_id):
            raise RuntimeError(f"Langfuse did not confirm the dataset-run link for question {item_id}")
        expected = sorted(scores_by_id[item_id])
        returned = sorted(score.name for score in item_result.evaluations)
        if returned != expected:
            raise RuntimeError(f"Langfuse evaluations for question {item_id}: expected {expected}, got {returned}")
    return {"run_name": result.run_name, "dataset_run_id": result.dataset_run_id,
            "dataset_run_url": result.dataset_run_url}
