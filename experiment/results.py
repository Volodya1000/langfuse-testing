import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean

from metrics.async_metric_runner import MetricScore
from utils.dataset_utils import Question


@dataclass
class QuestionResult:
    question: Question
    answer: str | None = None
    retrieved_contexts: list[str] | None = None
    target_model: str | None = None
    generation_model: str | None = None
    finish_reason: str | None = None
    response_seconds: float | None = None
    total_seconds: float | None = None
    request_error: str | None = None
    context_error: str | None = None
    scores: dict[str, MetricScore] = field(default_factory=dict)

    @property
    def status(self) -> str:
        if self.request_error:
            return "failed"
        if self.context_error or any(score.error for score in self.scores.values()):
            return "partial"
        return "succeeded"

    def record(self) -> dict:
        data = asdict(self)
        question = data.pop("question")
        return {**question, "status": self.status, **data}


def summarize_results(rows: list[QuestionResult], metrics: tuple[str, ...]) -> dict:
    statuses = {status: sum(row.status == status for row in rows) for status in ("succeeded", "failed", "partial")}
    per_metric = {}
    for name in metrics:
        values = [row.scores[name].value for row in rows if row.scores[name].value is not None]
        per_metric[name] = {
            "valid": len(values),
            "errors": len(rows) - len(values),
            "mean": mean(values) if values else None,
        }
    durations = [row.response_seconds for row in rows if not row.request_error and row.response_seconds is not None]
    return {
        "questions": {"total": len(rows), **statuses},
        "metrics": per_metric,
        "response_seconds": {"valid": len(durations), "errors": len(rows) - len(durations),
                             "mean": mean(durations) if durations else None},
    }


def write_json(path: Path, data: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_results(directory: Path, rows: list[QuestionResult], metrics: tuple[str, ...], manifest: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    summary = summarize_results(rows, metrics)
    records = [row.record() for row in rows]
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "summary.json", summary)
    write_json(directory / "questions.json", records)

    with (directory / "questions.csv").open("w", newline="", encoding="utf-8-sig") as file:
        csv_rows = []
        for record in records:
            row = dict(record)
            row["retrieved_contexts"] = json.dumps(row["retrieved_contexts"], ensure_ascii=False)
            for name, score in row.pop("scores").items():
                row.update({name: score["value"], f"{name}_error": score["error"], f"{name}_seconds": score["seconds"]})
            csv_rows.append(row)
        writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    with (directory / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["name", "valid", "errors", "mean"])
        writer.writeheader()
        for name, metric in summary["metrics"].items():
            writer.writerow({"name": name, **metric})
        writer.writerow({"name": "response_seconds", **summary["response_seconds"]})
    return summary
