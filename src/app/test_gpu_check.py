"""gpu_check without a GPU: the torch checks and the loader are faked. Run: py -3.13 -m pytest src/app -q"""
import json

import pytest

from src.app import backend as be
from src.app import gpu_check as gc
from src.app.test_gpu import FakeQwen


@pytest.fixture
def model(tmp_path, monkeypatch):
    d = tmp_path / "qwen"
    d.mkdir()
    (d / "config.json").write_text("{}", "utf-8")
    index = {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}
    (d / "model.safetensors.index.json").write_text(json.dumps(index), "utf-8")
    for name in index["weight_map"].values():
        (d / name).write_bytes(b"0")
    monkeypatch.setenv("VVQA_CROP_MODEL_DIR", str(d))
    monkeypatch.setattr(be, "load_env", lambda: "")
    return d


@pytest.fixture
def env_ok(monkeypatch):
    """Torch, torchvision and transformers checks pass without a GPU."""
    monkeypatch.setattr(gc, "check_torch", lambda gpu: "fake torch")
    monkeypatch.setattr(gc, "check_torchvision", lambda: "fake tv")
    monkeypatch.setattr(gc, "check_transformers", lambda: "fake tf")


def _run(**kw):
    lines = []
    code = gc.run(out=lines.append, **kw)
    return code, lines


def test_cuda_tag():
    assert gc._cuda_tag("2.11.0+cu128") == "cu128" and gc._cuda_tag("0.26.0") is None


def test_model_dir_ok(model):
    assert "2 shard(s)" in gc.check_model_dir()


def test_model_dir_empty(monkeypatch):
    monkeypatch.delenv("VVQA_CROP_MODEL_DIR", raising=False)
    with pytest.raises(gc.CheckFailed, match="VVQA_CROP_MODEL_DIR is empty"):
        gc.check_model_dir()


def test_model_dir_missing_shard(model):
    (model / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(gc.CheckFailed, match="model-00002-of-00002"):
        gc.check_model_dir()


def test_stops_at_first_failure(model, env_ok, monkeypatch):
    def no_cuda(gpu):
        raise gc.CheckFailed("CPU build")
    monkeypatch.setattr(gc, "check_torch", no_cuda)
    code, lines = _run(skip_load=True)
    assert code == 1 and lines[-1].startswith("FAIL  torch") and not any("model" in l for l in lines)


def test_skip_load(model, env_ok):
    code, lines = _run(skip_load=True)
    assert code == 0 and lines[-1].startswith("SKIP") and any(l.startswith("OK    model") for l in lines)


@pytest.fixture
def qwen(monkeypatch):
    """The backend's loader is a fake; VRAM numbers are zeros."""
    fake = FakeQwen(reply="VietVisionQA 2026")
    monkeypatch.setattr(be, "_QWEN", None)
    monkeypatch.setattr(be, "_load_generator", fake.loader)
    monkeypatch.setattr(gc, "_vram", lambda gpu, reset=False: (0.0, 0.0))
    return fake


def test_load_and_generate_through_the_backend(model, env_ok, qwen):
    code, lines = _run()
    assert code == 0 and qwen.loads == 1 and qwen.calls[0] == ((640, 200), gc.PROMPT)
    assert lines[-2].startswith("OK    generate") and "reads the sample text" in lines[-2]


def test_generate_that_misreads_still_passes_with_a_warning(model, env_ok, qwen):
    qwen.reply = "something else"
    code, lines = _run()
    assert code == 0 and "warning: sample text not found" in lines[-2]


def test_load_failure_is_reported(model, env_ok, qwen, monkeypatch):
    def broken(args):
        raise RuntimeError("Triton missing")
    monkeypatch.setattr(be, "_load_generator", broken)
    code, lines = _run()
    assert code == 1 and lines[-1].startswith("FAIL  load/generate") and "Triton missing" in lines[-1]


def test_cuda_oom_on_generate_is_reported(model, env_ok, qwen, monkeypatch):
    def oom(image, prompt):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
    monkeypatch.setattr(qwen, "generate", oom)
    code, lines = _run()
    assert code == 1 and "CUDA out of memory" in lines[-1]
