"""Resolve evaluation settings and reproduce SPEC 3.5 run identifiers."""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RunConfig:
    settings: dict
    question_ids: list[str]
    prompt_texts: dict[str, str]
    config_hash: str
    fixed_plans: dict[str, dict] = field(default_factory=dict)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_run(path: Path, *, root: Path = ROOT) -> RunConfig:
    """Hash the resolved YAML, including the versioned prompts and question manifest."""
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("The evaluation config must be a YAML mapping.")
    exp_id = settings.get("exp_id")
    if not isinstance(exp_id, str) or not re.fullmatch(r"E-\d+", exp_id):
        raise ValueError("Expected an experiment ID such as E-01.")
    manifest = (root / settings["dataset"]["questions"]).read_text(encoding="utf-8")
    ids = manifest.splitlines()
    if not ids or len(ids) != settings["dataset"]["count"] or len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("The question manifest must contain the configured number of distinct IDs.")

    if "prompt" in settings:
        if "prompts" in settings:
            raise ValueError("Use either prompt or prompts in the config.")
        prompt = (root / settings["prompt"]).read_text(encoding="utf-8")
        texts = {"answer": prompt.strip()}
        # Preserve the exact resolved representation used by the saved E-01 run.
        prompt_digest = _sha256(prompt)
    else:
        texts = {
            stage: (root / "prompts" / f"{name}.txt").read_text(encoding="utf-8")
            for stage, name in settings["prompts"].items()
        }
        prompt_digest = {stage: _sha256(text) for stage, text in texts.items()}
    resolved = {
        **settings, "prompt_sha256": prompt_digest, "question_manifest_sha256": _sha256(manifest),
    }
    if "question_file" in settings["dataset"]:
        source = root / settings["dataset"]["question_file"]
        resolved["question_file_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    fixed_plans = {}
    if "fixed_plans" in settings:
        raw_plans = (root / settings["fixed_plans"]).read_text(encoding="utf-8")
        fixed_plans = json.loads(raw_plans)
        if (not isinstance(fixed_plans, dict) or set(fixed_plans) != set(ids)
                or any(not isinstance(plan, dict) for plan in fixed_plans.values())):
            raise ValueError("Fixed plans must contain one plan object for every configured question ID.")
        resolved["fixed_plans_sha256"] = _sha256(raw_plans)
    digest = _sha256(json.dumps(resolved, sort_keys=True, separators=(",", ":")))[:8]
    return RunConfig(settings, ids, texts, digest, fixed_plans)
