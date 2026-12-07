import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from clients.langfuse_client import connect_langfuse, load_langfuse_dataset, publish_run
from clients.openwebui_client import openwebui_payload
from clients.target_client import ask_target
from experiment.experiment_runner import ExperimentRunner
from experiment.results import write_json, write_results
from metrics.async_metric_runner import error_text
from metrics.ragas_initializer import build_metrics
from settings import Settings
from settings.infrastructure_settings import PROJECT_ROOT
from settings.logger_config import logger, setup_logging
from settings.scenarios import SCENARIO_REGISTRY
from utils.dataset_utils import read_dataset


def positive_integer(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate Open WebUI or GraphRAG against the reference dataset")
    parser.add_argument("--scenario", choices=SCENARIO_REGISTRY, help="overrides SCENARIO")
    parser.add_argument("--limit", type=positive_integer, help="evaluate only the first N questions")
    parser.add_argument("--dataset-source", choices=("csv", "langfuse"), help="overrides DATASET_SOURCE")
    parser.add_argument("--dataset-csv", type=Path, help="overrides DATASET_CSV")
    parser.add_argument("--dataset", help="overrides DATASET_NAME")
    parser.add_argument("--langfuse", action=argparse.BooleanOptionalAction, default=None,
                        help="publish results to Langfuse, overriding LANGFUSE_TRACING")
    return parser.parse_args(argv)


def select_scenario(args, settings: Settings):
    name = args.scenario or settings.scenario
    try:
        return SCENARIO_REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown SCENARIO {name!r}. Choose from {', '.join(SCENARIO_REGISTRY)}.") from None


def git_revision() -> str | None:
    revision = os.environ.get("EVAL_GIT_REVISION")
    if revision:
        return revision
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                                text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def make_manifest(settings, scenario, dataset, selected, args, data_source, tracing, run_name, started):
    config = settings.model_dump(mode="json", exclude={
        "scenario", "dataset_csv", "dataset_name", "dataset_source", "results_dir", "langfuse_tracing",
        "judge_api_key", "graph_rag_token", "openwebui_token", "langfuse_public_key", "langfuse_secret_key",
    })
    for name in ("openwebui_body_json", "judge_extra_body_json"):
        canonical_body = json.dumps(config.pop(name), sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")
        config[f"{name}_sha256"] = hashlib.sha256(canonical_body).hexdigest()
    for name in ("graph_rag_url", "openwebui_url", "judge_base_url", "langfuse_host"):
        parts = urlsplit(config[name])
        config[name] = parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl()
    lock = PROJECT_ROOT / "uv.lock"
    return {
        "run_name": run_name,
        "started_at": started.isoformat(),
        "scenario": scenario.name,
        "search_mode": scenario.search_mode.value if scenario.search_mode else None,
        "dataset_source": data_source,
        "dataset": dataset.manifest(),
        "limit": args.limit,
        "evaluated_question_ids": [question.id for question in selected],
        "langfuse_tracing": tracing,
        "settings": config,
        "git_revision": git_revision(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("langfuse", "ragas", "langchain-openai", "langchain-huggingface",
                                                "sentence-transformers", "torch", "httpx")},
        },
    }


async def evaluate(settings, scenario, questions):
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    from ragas import SingleTurnSample

    limits = httpx.Limits(max_connections=settings.concurrency_limit,
                         max_keepalive_connections=settings.concurrency_limit)
    async with httpx.AsyncClient(limits=limits) as target_http, httpx.AsyncClient(limits=limits) as judge_http:
        metrics = build_metrics(settings, judge_http)
        runner = ExperimentRunner(
            ask=partial(ask_target, target_http, settings, scenario),
            graph_rag=scenario.search_mode is not None,
            make_sample=SingleTurnSample,
            metrics=metrics,
            concurrency=settings.concurrency_limit,
            metric_timeout=settings.metric_timeout_seconds,
        )
        return await runner.run(questions), runner.metric_names


def run(args, settings: Settings) -> int:
    scenario = select_scenario(args, settings)
    if scenario.search_mode is None:
        openwebui_payload(settings, [])
    data_source = args.dataset_source or settings.dataset_source
    dataset_name = args.dataset or settings.dataset_name
    tracing = args.langfuse if args.langfuse is not None else settings.langfuse_tracing
    started = datetime.now(timezone.utc)
    run_name = f"{scenario.name}-{started:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    directory = settings.results_dir / run_name

    connection = connect_langfuse(settings, tracing=tracing) if tracing or data_source == "langfuse" else nullcontext()
    with connection as langfuse:
        if data_source == "langfuse":
            dataset, langfuse_items = load_langfuse_dataset(langfuse, dataset_name)
        else:
            dataset = read_dataset(args.dataset_csv or settings.dataset_csv, dataset_name)
            langfuse_items = {}
        selected = dataset.questions[:args.limit]
        manifest = make_manifest(settings, scenario, dataset, selected, args, data_source, tracing, run_name, started)
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "manifest.json", {**manifest, "state": "running"})
        logger.info("Starting %s with %s questions from %s", run_name, len(selected), dataset.source)

        try:
            rows, metrics = asyncio.run(evaluate(settings, scenario, selected))
            manifest["generation_models"] = sorted({row.generation_model for row in rows if row.generation_model})
            manifest["target_reported_models"] = sorted({row.target_model for row in rows if row.target_model})
            manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
            summary = write_results(directory, rows, metrics, manifest)
            questions = summary["questions"]
            failed = questions["succeeded"] != questions["total"]
            manifest["state"] = "completed_with_errors" if failed else "completed"
            if tracing:
                manifest["langfuse_run"] = publish_run(langfuse, run_name, scenario.name, rows, langfuse_items,
                                                       settings.concurrency_limit)
        except (Exception, KeyboardInterrupt) as error:
            manifest["state"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            manifest["error"] = error_text(error)
            manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
            raise
        finally:
            write_json(directory / "manifest.json", manifest)
            logger.info("Run output: %s (%s)", directory, manifest["state"])
    return int(failed)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        settings = Settings()
        setup_logging(settings.log)
        return run(args, settings)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        logger.error("%s", error_text(error))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
