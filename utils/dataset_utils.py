import csv
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5


CSV_FIELDS = ("input", "expected_output", "answer_source")


@dataclass(frozen=True)
class Question:
    id: str
    input: str
    expected_output: str
    answer_source: str | None
    csv_row: int | None = None


@dataclass(frozen=True)
class Dataset:
    name: str
    questions: list[Question]
    source: str
    csv_sha256: str | None = None

    def manifest(self) -> dict:
        records = sorted((q.id, q.input, q.expected_output, q.answer_source) for q in self.questions)
        content = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        counts = Counter(q.answer_source for q in self.questions if q.answer_source)
        return {
            "dataset_name": self.name,
            "source": self.source,
            "csv_sha256": self.csv_sha256,
            "dataset_sha256": hashlib.sha256(content).hexdigest(),
            "question_count": len(records),
            "documents": dict(sorted(counts.items())),
            "questions_without_answer_source": len(records) - sum(counts.values()),
        }


def require_text(value: object, field: str, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: {field} must be a non-empty string")
    return value


def read_dataset(path: Path, dataset_name: str) -> Dataset:
    raw = path.read_bytes()
    with io.StringIO(raw.decode("utf-8-sig"), newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError(f"{path}: expected CSV header {','.join(CSV_FIELDS)}")
        questions = []
        seen = set()
        for row in reader:
            where = f"{path}:{reader.line_num}"
            if None in row:
                raise ValueError(f"{where}: unexpected CSV column")
            question, expected, source = (require_text(row[field], field, where) for field in CSV_FIELDS)
            key = json.dumps(["langfuse-testing", dataset_name, question, source], ensure_ascii=False)
            question_id = str(uuid5(NAMESPACE_URL, key))
            if question_id in seen:
                raise ValueError(f"{where}: duplicate question for the same answer_source")
            seen.add(question_id)
            questions.append(Question(question_id, question, expected, source, reader.line_num))
    if not questions:
        raise ValueError(f"{path}: dataset has no questions")
    return Dataset(dataset_name, questions, str(path), hashlib.sha256(raw).hexdigest())
