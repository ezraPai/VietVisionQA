"""Regression checks for benchmark scores and reproducible evaluation runs."""

from contextlib import closing
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx
import yaml
from PIL import Image

from src.agent.llm import OpenRouterClient
from src.eval import direct_answer, reasoned_answer
from src.eval.metrics import anls
from src.eval.questions import Question
from src.eval.run_config import ROOT, load_run
from src.eval.run_output import RunOutput, open_checkpoint, read_jsonl, result_validator
from src.ids import ABSTAIN


class AnlsHandChecks(unittest.TestCase):
    def test_five_hand_calculated_scores(self):
        cases = [
            ("exact", "4.200 VND", ["4.200 VND"], 1.0),
            ("near", "abcd", ["abcx"], 0.75),  # Three common characters out of four.
            ("below threshold", "abcd", ["axyz"], 0.0),  # Raw similarity 0.25.
            ("multiple gold answers", "Hue", ["Saigon", "Hue"], 1.0),
            ("abstention", ABSTAIN, [ABSTAIN], 1.0),
        ]
        for label, prediction, gold, expected in cases:
            with self.subTest(case=label):
                self.assertAlmostEqual(anls(prediction, gold), expected)


class HarnessTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.results = self.work / "results"
        stdout = patch("sys.stdout", new_callable=StringIO)
        stdout.start()
        self.addCleanup(stdout.stop)

    def small_config(self, original, ids):
        settings = load_run(original).settings
        manifest = self.work / "ids.txt"
        manifest.write_text("\n".join(ids) + "\n", encoding="utf-8")
        settings["dataset"] = dict(settings["dataset"], questions=str(manifest), count=len(ids))
        path = self.work / "run.yaml"
        path.write_text(yaml.safe_dump(settings), encoding="utf-8")
        return path

    def test_resolved_config_keeps_existing_b1_hash_and_changes_for_settings(self):
        existing = load_run(direct_answer.DEFAULT_CONFIG)
        self.assertEqual(existing.config_hash, "abc0e4da")
        config_path = self.small_config(direct_answer.DEFAULT_CONFIG, ["test"])
        run = load_run(config_path)
        original = RunOutput(run, self.results)
        config_path.write_text(yaml.safe_dump(run.settings, sort_keys=False), encoding="utf-8")
        self.assertEqual(RunOutput(load_run(config_path), self.results).output, original.output)

        changed = run.settings
        changed["model"]["max_new_tokens"] += 1
        config_path.write_text(yaml.safe_dump(changed), encoding="utf-8")
        self.assertNotEqual(RunOutput(load_run(config_path), self.results).output, original.output)

    def test_finalize_setting_is_off_by_default_and_enters_the_hash(self):
        # T-024: configs without the key keep the hashes of the saved E-03 runs.
        self.assertEqual(load_run(ROOT / "configs/reasoned_answer_gate.yaml").config_hash, "2d3f5b7f")
        self.assertEqual(load_run(ROOT / "configs/reasoned_answer_gate_t020.yaml").config_hash, "e6145dda")
        path = self.small_config(ROOT / "configs/reasoned_answer_gate_t020.yaml", ["a"])
        plain = load_run(path)
        self.assertNotIn("finalize", plain.prompt_texts)
        settings = dict(plain.settings, finalize_max_tokens=2048)
        settings["prompts"] = {**settings["prompts"], "finalize": "finalize_v1"}
        path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        run = load_run(path)
        self.assertNotEqual(run.config_hash, plain.config_hash)
        self.assertIn("answer", run.prompt_texts["finalize"].lower())

    def test_editing_prompt_text_changes_the_run_hash(self):
        path = self.small_config(direct_answer.DEFAULT_CONFIG, ["test"])
        settings = load_run(path).settings
        prompt = self.work / "prompt.txt"
        prompt.write_text("First prompt", encoding="utf-8")
        settings["prompt"] = str(prompt)
        path.write_text(yaml.safe_dump(settings), encoding="utf-8")
        first = load_run(path).config_hash
        prompt.write_text("Revised prompt", encoding="utf-8")
        self.assertNotEqual(load_run(path).config_hash, first)

    def test_b1_limit_resumes_and_reuses_completed_run(self):
        path = self.small_config(direct_answer.DEFAULT_CONFIG, ["2", "1"])
        rows = {qid: Question(qid, "1018.jpg", f"Question {qid}.", "answer") for qid in ("2", "1")}
        generate = Mock(return_value=("answer", 8, 1))
        args = ["--config", str(path), "--results-dir", str(self.results)]
        output = RunOutput(load_run(path), self.results)
        with (
            patch.object(direct_answer, "_load_questions", return_value=rows),
            patch.object(direct_answer, "_load_generator", return_value=generate),
            patch.object(direct_answer, "_load_image", side_effect=lambda *_: Image.new("RGB", (4, 4))),
        ):
            self.assertEqual(direct_answer.main([*args, "--limit", "1"]), 0)
            self.assertFalse(output.output.exists())
            with closing(open_checkpoint(output.checkpoint)) as database:
                self.assertEqual(output.pending(database), ["1"])
            self.assertEqual(direct_answer.main(args), 0)
            initial = output.output.read_bytes()
            self.assertEqual(direct_answer.main(args), 0)
            self.assertEqual(output.output.read_bytes(), initial)
        self.assertEqual(generate.call_count, 2)
        self.assertEqual([row["qid"] for row in output.read_complete()], ["2", "1"])

        # An existing trace must match the manifest in the same order.
        lines = output.traces.read_bytes().splitlines()
        output.traces.write_bytes(b"\n".join(reversed(lines)) + b"\n")
        with self.assertRaisesRegex(ValueError, "question manifest"):
            output.read_complete()

    def test_b3_runner_writes_the_same_schema_and_preserves_tool_logs(self):
        archived = ROOT / "results/T-017/answers_20261211_084557.jsonl"
        results = read_jsonl(archived)[:2]
        traces = read_jsonl(archived.with_suffix(".traces.jsonl"))[:2]
        ids = [row["qid"] for row in results]
        path = self.small_config(reasoned_answer.DEFAULT_CONFIG, ids)
        questions = {
            row["qid"]: Question(row["qid"], "1018.jpg", row["question"], row["gold"][0])
            for row in results
        }
        args = ["--config", str(path), "--results-dir", str(self.results)]
        client = Mock()
        with (
            patch.object(reasoned_answer, "load_questions", return_value=questions),
            patch.object(reasoned_answer, "load_evidence"),
            patch.object(reasoned_answer, "load_env", return_value="test-key") as key,
            patch.object(reasoned_answer, "qwen_crop_generator"),
            patch.object(reasoned_answer, "OpenRouterClient", return_value=client),
            patch.object(reasoned_answer, "run_question", side_effect=list(zip(results, traces))) as infer,
        ):
            self.assertEqual(reasoned_answer.main([*args, "--budget", "0.1", "--limit", "1"]), 0)
            self.assertEqual(reasoned_answer.main([*args, "--budget", "0.1"]), 0)
            self.assertEqual(reasoned_answer.main([*args, "--check-results"]), 0)
        self.assertEqual(infer.call_count, 2)
        self.assertEqual(key.call_count, 2)
        self.assertEqual(client.close.call_count, 2)
        self.assertEqual(infer.call_args.kwargs["max_rounds"], 3)
        self.assertEqual(infer.call_args.kwargs["prompt_texts"], load_run(path).prompt_texts)
        output = RunOutput(load_run(path), self.results)
        processed = output.read_complete()
        self.assertIsNone(output.archive_failed_run())
        self.assertTrue(all(result_validator().is_valid(row) for row in processed))
        self.assertEqual([row["tool_calls"] for row in processed], [row["tool_calls"] for row in results])
        self.assertEqual(read_jsonl(output.traces), traces)

    def test_b3_archives_blank_failures_and_stops_on_the_first_api_error(self):
        ids = ["one", "two", "three"]
        path = self.small_config(reasoned_answer.DEFAULT_CONFIG, ids)
        run = load_run(path)
        output = RunOutput(run, self.results)
        questions = {qid: Question(qid, "1018.jpg", "Question?", "answer") for qid in ids}
        with closing(open_checkpoint(output.checkpoint)) as database:
            for qid in ids:
                row = {
                    "qid": qid, "exp_id": output.exp_id, "system": output.system,
                    "config_hash": run.config_hash, "question": "Question?", "gold": ["answer"],
                    "pred": "", "anls": 0, "plan": {}, "cited_regions": [], "tool_calls": [],
                    "n_rounds": 0, "abstained": False, "latency_s": 0,
                    "tokens_in": 0, "tokens_out": 0, "cost_usd": 0, "error": "plan failed",
                }
                output.save(database, row, {"qid": qid, "calls": []})
            output.publish(database)
        original = {f.name: f.read_bytes() for f in (output.output, output.traces, output.checkpoint)}
        other_run = output.output.with_name("saved-gate.jsonl")
        other_run.write_bytes(b"saved")

        handler = Mock(return_value=httpx.Response(402, json={"error": {"message": "Mock credit error"}}))
        client = OpenRouterClient("test-key", transport=httpx.MockTransport(handler))
        with (
            patch.object(reasoned_answer, "load_questions", return_value=questions),
            patch.object(reasoned_answer, "load_evidence"),
            patch.object(reasoned_answer, "load_env", return_value="test-key"),
            patch.object(reasoned_answer, "qwen_crop_generator"),
            patch.object(reasoned_answer, "OpenRouterClient", return_value=client),
            patch("sys.stderr", new_callable=StringIO) as stderr,
        ):
            code = reasoned_answer.main([
                "--config", str(path), "--results-dir", str(self.results),
                "--budget", "0.5", "--workers", "8", "--retry-failed-run",
            ])

        self.assertEqual(code, 1)
        self.assertEqual(handler.call_count, 1)
        self.assertIn("Question one: plan failed: HTTP 402:", stderr.getvalue())
        self.assertIn("Mock credit error", stderr.getvalue())
        self.assertIsNone(output.read_complete())
        with closing(open_checkpoint(output.checkpoint)) as database:
            self.assertEqual(output.pending(database), ids)
        archive, = (self.results / "failed-runs").iterdir()
        self.assertEqual({f.name: f.read_bytes() for f in archive.iterdir()}, original)
        self.assertEqual(other_run.read_bytes(), b"saved")

    def test_b3_runner_passes_the_finalize_setting_through(self):
        archived = ROOT / "results/T-017/answers_20261211_084557.jsonl"
        results = read_jsonl(archived)[:1]
        traces = read_jsonl(archived.with_suffix(".traces.jsonl"))[:1]
        ids = [row["qid"] for row in results]
        questions = {row["qid"]: Question(row["qid"], "1018.jpg", row["question"], row["gold"][0]) for row in results}
        for finalize in (False, True):
            with self.subTest(finalize=finalize):
                path = self.small_config(reasoned_answer.DEFAULT_CONFIG, ids)
                settings = yaml.safe_load(path.read_text(encoding="utf-8"))
                if finalize:
                    settings["prompts"]["finalize"] = "finalize_v1"
                    settings["finalize_max_tokens"] = 2048
                path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
                with TemporaryDirectory() as out, (
                    patch.object(reasoned_answer, "load_questions", return_value=questions)), (
                    patch.object(reasoned_answer, "load_evidence")), (
                    patch.object(reasoned_answer, "load_env", return_value="test-key")), (
                    patch.object(reasoned_answer, "qwen_crop_generator")), (
                    patch.object(reasoned_answer, "OpenRouterClient", return_value=Mock())), (
                    patch.object(reasoned_answer, "run_question", side_effect=[(results[0], traces[0])])) as infer:
                    code = reasoned_answer.main(["--config", str(path), "--results-dir", out, "--budget", "0.1"])
                kwargs = infer.call_args.kwargs
                self.assertEqual(code, 0)
                self.assertEqual((kwargs["finalize"], kwargs["finalize_max_tokens"]),
                                 ("finalize_v1", 2048) if finalize else (None, None))

    def test_b3_runner_passes_evidence_selection_and_rejects_unknown_values(self):
        archived = ROOT / "results/T-017/answers_20261211_084557.jsonl"
        results = read_jsonl(archived)[:1]
        traces = read_jsonl(archived.with_suffix(".traces.jsonl"))[:1]
        ids = [row["qid"] for row in results]
        questions = {row["qid"]: Question(row["qid"], "1018.jpg", row["question"], row["gold"][0]) for row in results}
        hashes = {}
        for value in (None, "targets_v1"):
            with self.subTest(selection=value):
                path = self.small_config(reasoned_answer.DEFAULT_CONFIG, ids)
                settings = yaml.safe_load(path.read_text(encoding="utf-8"))
                if value:
                    settings["evidence_selection"] = value
                path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
                hashes[value] = load_run(path).config_hash
                with TemporaryDirectory() as out, (
                    patch.object(reasoned_answer, "load_questions", return_value=questions)), (
                    patch.object(reasoned_answer, "load_evidence")), (
                    patch.object(reasoned_answer, "load_env", return_value="test-key")), (
                    patch.object(reasoned_answer, "qwen_crop_generator")), (
                    patch.object(reasoned_answer, "OpenRouterClient", return_value=Mock())), (
                    patch.object(reasoned_answer, "run_question", side_effect=[(results[0], traces[0])])) as infer:
                    self.assertEqual(reasoned_answer.main(["--config", str(path), "--results-dir", out, "--budget", "0.1"]), 0)
                self.assertEqual(infer.call_args.kwargs["evidence_selection"], value)
        self.assertNotEqual(hashes[None], hashes["targets_v1"])
        path = self.small_config(reasoned_answer.DEFAULT_CONFIG, ["1"])
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
        settings["evidence_selection"] = "targets_v2"
        path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        with self.assertRaises(SystemExit), patch("sys.stderr", new=StringIO()):
            reasoned_answer.main(["--config", str(path), "--results-dir", str(self.results), "--budget", "0.1"])

    def test_b3_runner_rejects_inconsistent_finalize_settings(self):
        path = self.small_config(reasoned_answer.DEFAULT_CONFIG, ["1"])
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
        settings["prompts"]["finalize"] = "finalize_v1"  # no finalize_max_tokens
        path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        with self.assertRaises(SystemExit), patch("sys.stderr", new=StringIO()):
            reasoned_answer.main(["--config", str(path), "--results-dir", str(self.results), "--budget", "0.1"])


if __name__ == "__main__":
    unittest.main()
