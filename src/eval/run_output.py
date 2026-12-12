"""Store resumable results and publish matching SPEC 3.5 JSONL files."""

import json
import os
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from math import isclose
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from src.eval.metrics import anls
from src.eval.run_config import RunConfig
from src.ids import ABSTAIN


ROOT = Path(__file__).resolve().parents[2]


def result_validator() -> Draft202012Validator:
    schemas = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in (ROOT / "schemas").glob("*.schema.json")
    }
    registry = Registry().with_resources(
        (name, Resource.from_contents(schema)) for name, schema in schemas.items()
    )
    return Draft202012Validator(schemas["result.schema.json"], registry=registry)


def open_checkpoint(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path)
    database.execute(
        "CREATE TABLE IF NOT EXISTS predictions "
        "(qid TEXT PRIMARY KEY, result TEXT NOT NULL, trace TEXT NOT NULL)"
    )
    return database


def save_prediction(database: sqlite3.Connection, result: dict, trace: dict) -> None:
    if result["qid"] != trace["qid"]:
        raise ValueError("Result and trace question IDs differ.")
    with database:
        database.execute(
            "INSERT OR IGNORE INTO predictions (qid, result, trace) VALUES (?, ?, ?)",
            (result["qid"], json.dumps(result, ensure_ascii=False), json.dumps(trace, ensure_ascii=False)),
        )


def publish_jsonl(path: Path, rows: Sequence[str]) -> None:
    """Publish a complete JSONL file without replacing an existing result."""
    data = ("\n".join(rows) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as output:
        temporary = Path(output.name)
    try:
        temporary.write_bytes(data)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Existing output differs at {path}.")
    finally:
        temporary.unlink(missing_ok=True)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def is_unanswered_error(row: dict) -> bool:
    """Identify a blank error row with no recorded model usage."""
    return bool(row["error"]) and not row["pred"].strip() and not any(
        row[key] for key in ("tokens_in", "tokens_out", "cost_usd")
    )


class RunOutput:
    """Resume one configured run and publish its validated result and trace pair."""

    def __init__(self, run: RunConfig, results_dir: Path):
        self.run = run
        self.exp_id = run.settings["exp_id"]
        self.system = run.settings["system"]
        self.output = results_dir / self.exp_id / f"{run.config_hash}.jsonl"
        self.traces = self.output.with_suffix(".traces.jsonl")
        self.checkpoint = results_dir / ".checkpoints" / self.exp_id / f"{run.config_hash}.sqlite3"
        self._expected = set(run.question_ids)
        self._validator = result_validator()

    def _validate(self, result: dict, trace: dict) -> None:
        self._validator.validate(result)
        qid = result["qid"]
        if qid != trace.get("qid") or qid not in self._expected:
            raise ValueError(f"Invalid result/trace question ID: {qid}.")
        if (result["exp_id"], result["system"], result["config_hash"]) != (
            self.exp_id, self.system, self.run.config_hash,
        ):
            raise ValueError(f"Result metadata does not match the run for {qid}.")
        if not isclose(result["anls"], anls(result["pred"], result["gold"]), abs_tol=1e-12):
            raise ValueError(f"Stored ANLS differs from the benchmark scorer for {qid}.")
        if result["abstained"] != (result["pred"] == ABSTAIN):
            raise ValueError(f"Stored abstention flag differs from the answer for {qid}.")
        calls = trace.get("calls")
        if not isinstance(calls, list) or any(
            not isinstance(call, dict)
            or call.get("stage") not in {"plan", "reason", "answer"}
            or not isinstance(call.get("messages"), list)
            or not all(isinstance(message, dict) for message in call["messages"])
            for call in calls
        ):
            raise ValueError(f"Invalid trace calls for {qid}.")

    def read_complete(self) -> list[dict] | None:
        if not self.output.is_file():
            return None
        results, traces = read_jsonl(self.output), read_jsonl(self.traces)
        for rows in (results, traces):
            if [row["qid"] for row in rows] != self.run.question_ids:
                raise ValueError(f"Existing run does not match the question manifest: {self.output}")
        for result, trace in zip(results, traces):
            self._validate(result, trace)
        return results

    def archive_failed_run(self) -> Path | None:
        """Move an entirely failed run aside before retrying its question IDs."""
        rows = self.read_complete() or []
        if self.checkpoint.is_file():
            uri = self.checkpoint.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as database:
                for result_json, trace_json in database.execute("SELECT result, trace FROM predictions"):
                    result = json.loads(result_json)
                    self._validate(result, json.loads(trace_json))
                    rows.append(result)
        if not rows or not all(is_unanswered_error(row) for row in rows):
            return None

        directory = self.output.parent.parent / "failed-runs"
        directory.mkdir(parents=True, exist_ok=True)
        archive = Path(mkdtemp(prefix=f"{self.exp_id}-{self.run.config_hash}-", dir=directory))
        moved = []
        try:
            for path in (self.output, self.traces, self.checkpoint):
                if path.is_file():
                    path.replace(archive / path.name)
                    moved.append(path)
        except OSError:
            for path in reversed(moved):
                (archive / path.name).replace(path)
            archive.rmdir()
            raise

        print(f"Archived failed {self.exp_id} run at {archive}. First recorded error: {rows[0]['error']}", flush=True)
        return archive

    def pending(self, database: sqlite3.Connection) -> list[str]:
        done = {qid for (qid,) in database.execute("SELECT qid FROM predictions")}
        if not done <= self._expected:
            raise ValueError(f"Checkpoint contains question IDs outside the configured manifest: {self.checkpoint}")
        return [qid for qid in self.run.question_ids if qid not in done]

    def save(self, database: sqlite3.Connection, result: dict, trace: dict) -> None:
        self._validate(result, trace)
        save_prediction(database, result, trace)

    def publish(self, database: sqlite3.Connection) -> list[dict]:
        saved = {
            qid: (result, trace)
            for qid, result, trace in database.execute("SELECT qid, result, trace FROM predictions")
        }
        if saved.keys() != self._expected:
            raise ValueError("The checkpoint does not match the full manifest.")
        results, traces = zip(*(saved[qid] for qid in self.run.question_ids))
        records = [json.loads(result) for result in results]
        for record, trace in zip(records, traces):
            self._validate(record, json.loads(trace))
        publish_jsonl(self.traces, traces)
        publish_jsonl(self.output, results)
        return records


def print_scores(rows: list[dict], path: Path) -> None:
    score = sum(row["anls"] for row in rows) / len(rows)
    errors = sum(row["error"] is not None for row in rows)
    abstentions = sum(row["abstained"] for row in rows)
    print(f"{len(rows)} results at {path}. Mean ANLS: {score:.4f}. Errors: {errors}. Abstentions: {abstentions}.")
