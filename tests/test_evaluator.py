
import asyncio
import csv
import json
import os
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from pydantic import ValidationError
from clients.target_client import ask_target
from clients.langfuse_client import load_langfuse_dataset, publish_run, upload_dataset

from experiment.experiment_runner import ExperimentRunner
from experiment.results import QuestionResult, summarize_results, write_results
from metrics.async_metric_runner import MetricScore
from main import make_manifest, parse_args, select_scenario
from settings import Settings
from utils.context_extrcation import extract_retrieved_contexts
from utils.dataset_utils import Question, read_dataset


class EvaluatorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"RAGAS_DO_NOT_TRACK": "true", "HF_HUB_OFFLINE": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_judge_api_key_defaults_to_stack_key(self):
        self.assertEqual(Settings(_env_file=None).judge_api_key.get_secret_value(), "local-vllm")

    def test_rejects_graph_top_k_above_api_limit(self):
        self.assertEqual(Settings(_env_file=None, graph_rag_top_k=100).graph_rag_top_k, 100)
        with self.assertRaisesRegex(ValidationError, r"graph_rag_top_k"):
            Settings(_env_file=None, graph_rag_top_k=101)

    def test_manifest_hashes_extra_bodies_without_serializing_nested_credentials(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "questions.csv")
            path.write_text("input,expected_output,answer_source\nQuestion,Answer,source.pdf\n", encoding="utf-8")
            dataset = read_dataset(path, "experiment")

        body = {"metadata": {"api_key": "webui-nested-secret"}, "params": {"seed": 42}}
        extra = {"provider": [{"token": "judge-nested-secret"}], "top_k": 8}
        settings = Settings(_env_file=None, openwebui_body_json=body, judge_extra_body_json=extra,
                            graph_rag_top_k=42, judge_model="configured-judge")
        args = parse_args(["--scenario", "global"])
        scenario = select_scenario(args, settings)
        started = datetime(2026, 12, 7, tzinfo=timezone.utc)

        def manifest_config(config):
            with patch("main.git_revision", return_value="example-rev"), patch("main.version", return_value="1.0"):
                return make_manifest(config, scenario, dataset, dataset.questions, args, "csv", False, "run",
                                     started)["settings"]

        manifest = manifest_config(settings)
        raw = json.dumps(manifest)
        self.assertNotIn("webui-nested-secret", raw)
        self.assertNotIn("judge-nested-secret", raw)
        self.assertEqual(manifest["graph_rag_top_k"], 42)
        self.assertEqual(manifest["judge_model"], "configured-judge")
        self.assertRegex(manifest["openwebui_body_json_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(manifest["judge_extra_body_json_sha256"], r"^[0-9a-f]{64}$")
        reordered = settings.model_copy(update={"openwebui_body_json": dict(reversed(list(body.items())))})
        self.assertEqual(manifest_config(reordered)["openwebui_body_json_sha256"], manifest["openwebui_body_json_sha256"])
        changed = settings.model_copy(update={"judge_extra_body_json": {**extra, "top_k": 9}})
        self.assertNotEqual(manifest_config(changed)["judge_extra_body_json_sha256"],
                            manifest["judge_extra_body_json_sha256"])

    def test_scenario_from_env_file_and_cli_override(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, ".env")
            path.write_text("SCENARIO=local_ppr\n", encoding="utf-8")
            self.assertEqual(select_scenario(parse_args([]), Settings(_env_file=path)).search_mode, "local_ppr")
            args = parse_args(["--scenario", "openwebui", "--limit", "1"])
            self.assertIsNone(select_scenario(args, Settings(_env_file=path)).search_mode)
            self.assertEqual(args.limit, 1)

    async def test_dispatches_target_payload_without_answer_source(self):
        requests = []
        def respond(request):
            requests.append((str(request.url), request.headers.get("authorization"), json.loads(request.content)))
            return httpx.Response(200, json={"choices": [{"message": {"content": "Answer"}}]})

        settings = Settings(
            _env_file=None, system_prompt="Configured system prompt", graph_rag_top_k=12,
            graph_rag_url="http://graph.test/v1/chat/completions", graph_rag_token="graph-secret",
            openwebui_url="http://webui.test/api/chat/completions", openwebui_token="web-secret",
            openwebui_model_id="baseline", openwebui_knowledge_id="corpus",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            for name in ("global", "local_ppr", "openwebui"):
                await ask_target(http, settings, select_scenario(parse_args(["--scenario", name]), settings), "Question")
        self.assertEqual([x[0] for x in requests], [
            "http://graph.test/v1/chat/completions", "http://graph.test/v1/chat/completions",
            "http://webui.test/api/chat/completions",
        ])
        self.assertEqual([x[1] for x in requests], ["Bearer graph-secret", "Bearer graph-secret", "Bearer web-secret"])
        for request, mode in zip(requests[:2], ("global", "local_ppr")):
            self.assertEqual(request[2]["search_mode"], mode)
            self.assertEqual(request[2]["top_k"], 12)
        baseline = requests[2][2]
        self.assertEqual(baseline["model"], "baseline")
        self.assertEqual(baseline["files"], [{"type": "collection", "id": "corpus"}])
        self.assertNotIn("search_mode", baseline)
        for _, _, payload in requests:
            self.assertEqual(payload["messages"], [
                {"role": "system", "content": "Configured system prompt"},
                {"role": "user", "content": "Question"},
            ])

    def test_uses_actual_graph_context_without_substituting_source_snippets(self):
        self.assertEqual(extract_retrieved_contexts({
            "retrieved_contexts": ["Summary", "Triples", "Budgeted chunk"],
            "sources": [{"text": "Unbudgeted text"}],
        }, graph_rag=True), ["Summary", "Triples", "Budgeted chunk"])
        with self.assertRaisesRegex(ValueError, "retrieved_contexts"):
            extract_retrieved_contexts({"sources": [{"text": "Raw chunk"}]}, graph_rag=True)

    def test_reads_webui_document_text_in_returned_order(self):
        response = {"sources": [{"source": {"name": "a.pdf"}, "document": ["First", "Second"]},
                                {"source": {"name": "b.pdf"}, "document": ["Third"]}]}
        self.assertEqual(extract_retrieved_contexts(response, graph_rag=False), ["First", "Second", "Third"])

    def test_stable_import_upserts_without_adding_duplicate_questions(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "questions.csv")
            path.write_text("input,expected_output,answer_source\nQuestion,Answer,source.pdf\n", encoding="utf-8")
            dataset = read_dataset(path, "experiment")
            other = read_dataset(path, "comparison")
            self.assertNotEqual(dataset.questions[0].id, other.questions[0].id)

            uploaded = {}
            def upsert(**kwargs):
                uploaded[kwargs["id"]] = kwargs
            client = SimpleNamespace(create_dataset=lambda **kw: None, create_dataset_item=upsert)
            upload_dataset(client, dataset)
            upload_dataset(client, read_dataset(path, "experiment"))
            self.assertEqual(len(uploaded), 1)
            item = next(iter(uploaded.values()))
            self.assertEqual(item["input"], "Question")
            self.assertEqual(item["expected_output"], "Answer")
            self.assertEqual(item["metadata"]["answer_source"], "source.pdf")

    def test_malformed_csv_is_rejected(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "broken.csv")
            path.write_text("input,expected_output,answer_source\nQuestion,,source.pdf\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected_output"):
                read_dataset(path, "experiment")

    def test_missing_dataset_is_an_error(self):
        def not_found(name):
            raise RuntimeError("Dataset not found")
        with self.assertRaisesRegex(RuntimeError, "not found"):
            load_langfuse_dataset(SimpleNamespace(get_dataset=not_found), "missing")


    def test_publication_rejects_missing_dataset_link_with_same_result_count(self):
        row = QuestionResult(Question("item-a", "Question", "Reference", "source.pdf"))
        item = SimpleNamespace(id="item-a", dataset_id="dataset-a")

        def run_experiment(*, data, task, evaluators, **kwargs):
            output = task(item=data[0])
            evaluations = evaluators[0](output=output)
            result_item = SimpleNamespace(item=item, output=output, evaluations=evaluations, dataset_run_id=None)
            return SimpleNamespace(item_results=[result_item], run_name="run", dataset_run_id=None, dataset_run_url=None)

        client = SimpleNamespace(run_experiment=run_experiment)
        with self.assertRaisesRegex(RuntimeError, r"dataset-run link.*item-a"):
            publish_run(client, "run", "global", [row], {"item-a": item}, concurrency=1)

    def test_publication_rejects_missing_evaluation_with_same_result_count(self):
        row = QuestionResult(
            Question("item-a", "Question", "Reference", "source.pdf"),
            response_seconds=0.1,
            scores={"Faithfulness": MetricScore(value=0.0), "AnswerSimilarity": MetricScore(error="Judge failed")},
        )
        remote = SimpleNamespace(id="item-a", dataset_id="dataset-a")
        for remote_items in ({}, {"item-a": remote}):
            with self.subTest(dataset_source="langfuse" if remote_items else "csv"):
                def run_experiment(*, data, task, evaluators, **kwargs):
                    output = task(item=data[0])
                    evaluations = [score for score in evaluators[0](output=output) if score.name != "Faithfulness"]
                    run_id = "dataset-run-a" if remote_items else None
                    result_item = SimpleNamespace(item=data[0], output=output, evaluations=evaluations,
                                                  dataset_run_id=run_id)
                    return SimpleNamespace(item_results=[result_item], run_name="run", dataset_run_id=run_id,
                                           dataset_run_url=None)

                client = SimpleNamespace(run_experiment=run_experiment)
                with self.assertRaisesRegex(RuntimeError, r"evaluations.*item-a.*Faithfulness"):
                    publish_run(client, "run", "global", [row], remote_items, concurrency=1)

    def test_publication_excludes_missing_scores_without_rejecting_valid_zero(self):
        row = QuestionResult(
            Question("item-a", "Question", "Reference", "source.pdf"),
            scores={"Faithfulness": MetricScore(value=0.0), "AnswerSimilarity": MetricScore(error="Judge failed")},
        )
        remote = SimpleNamespace(id="item-a", dataset_id="dataset-a")

        def run_experiment(*, data, task, evaluators, **kwargs):
            output = task(item=data[0])
            evaluations = evaluators[0](output=output)
            self.assertEqual([(score.name, score.value) for score in evaluations], [("Faithfulness", 0.0)])
            result_item = SimpleNamespace(item=data[0], output=output, evaluations=evaluations,
                                          dataset_run_id="dataset-run-a")
            return SimpleNamespace(item_results=[result_item], run_name="run", dataset_run_id="dataset-run-a",
                                   dataset_run_url=None)

        client = SimpleNamespace(run_experiment=run_experiment)
        self.assertEqual(
            publish_run(client, "run", "global", [row], {"item-a": remote}, concurrency=1)["dataset_run_id"],
            "dataset-run-a",
        )

    async def test_result_records_transport_metric_and_nonfinite_failures(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "questions.csv"
            path.write_text("input,expected_output,answer_source\nOk,Reference,source.pdf\nBroken,Reference,source.pdf\n",
                            encoding="utf-8")
            dataset = read_dataset(path, "experiment")

            async def answer(question):
                if question == "Broken":
                    raise RuntimeError("target unreachable")
                return {"choices": [{"message": {"content": "Actual answer"}}],
                        "generation_model": "local-model", "retrieved_contexts": ["Actual context"]}, 0.2

            class Metric:
                requires_context = False
                def __init__(self, value):
                    self.value = value
                async def single_turn_ascore(self, sample):
                    if isinstance(self.value, Exception):
                        raise self.value
                    return self.value

            runner = ExperimentRunner(
                ask=answer, graph_rag=True, make_sample=SimpleNamespace,
                metrics={"ContextPrecision": Metric(0.0), "AnswerSimilarity": Metric(float("nan")),
                         "Faithfulness": Metric(RuntimeError("bad output"))},
                concurrency=1, metric_timeout=1,
            )
            rows = await runner.run(dataset.questions)
            summary = summarize_results(rows, runner.metric_names)
            self.assertEqual(summary["questions"], {"total": 2, "succeeded": 0, "failed": 1, "partial": 1})
            self.assertEqual(summary["metrics"]["ContextPrecision"], {"valid": 1, "errors": 1, "mean": 0.0})
            self.assertEqual(summary["metrics"]["Faithfulness"], {"valid": 0, "errors": 2, "mean": None})
            write_results(directory, rows, runner.metric_names, {"scenario": "global"})
            serialized = json.loads((directory / "questions.json").read_text(encoding="utf-8"))
            self.assertEqual(serialized[0]["answer"], "Actual answer")
            self.assertEqual(serialized[0]["retrieved_contexts"], ["Actual context"])
            self.assertEqual(serialized[0]["generation_model"], "local-model")
            self.assertIsNone(serialized[0]["scores"]["AnswerSimilarity"]["value"])
            self.assertIn("bad output", serialized[0]["scores"]["Faithfulness"]["error"])
            self.assertIn("target unreachable", serialized[1]["request_error"])
            with (directory / "questions.csv").open(newline="", encoding="utf-8-sig") as file:
                reader = csv.DictReader(file)
                self.assertEqual(next(reader)["ContextPrecision"], "0.0")

    async def test_concurrency_is_bounded_and_results_keep_input_order(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "questions.csv")
            path.write_text("input,expected_output,answer_source\nFirst,A,a\nSecond,B,b\nThird,C,c\n", encoding="utf-8")
            questions = read_dataset(path, "experiment").questions

        in_progress = 0
        peak = 0
        async def answer(question):
            nonlocal in_progress, peak
            in_progress += 1
            peak = max(peak, in_progress)
            await asyncio.sleep(0.01 if question == "First" else 0)
            in_progress -= 1
            return {"choices": [{"message": {"content": question}}], "retrieved_contexts": []}, 0.01

        runner = ExperimentRunner(ask=answer, graph_rag=True, make_sample=SimpleNamespace, metrics={}, concurrency=2, metric_timeout=1)
        rows = await runner.run(questions)
        self.assertEqual(peak, 2)
        self.assertEqual([row.answer for row in rows], ["First", "Second", "Third"])
