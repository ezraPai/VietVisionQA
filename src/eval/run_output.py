"""Store resumable results and publish matching SPEC 3.5 JSONL files."""

import json
import os
import sqlite3
from pathlib import Path
from tempfile import NamedTemporaryFile

from jsonschema import Draft202012Validator
from referencing import Registry, Resource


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


def publish_jsonl(path: Path, rows: list[str]) -> None:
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
