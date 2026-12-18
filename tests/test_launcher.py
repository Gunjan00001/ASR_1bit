"""Tests for the cross-platform one-command launcher (start.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_start_module():
    spec = importlib.util.spec_from_file_location("start_launcher", ROOT / "start.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_port_argument_parsing(monkeypatch):
    start = _load_start_module()
    monkeypatch.delenv("ASR_PORT", raising=False)
    assert start._port([]) == "7860"
    assert start._port(["--port", "8080"]) == "8080"
    assert start._port(["--port=9001"]) == "9001"
    monkeypatch.setenv("ASR_PORT", "7777")
    assert start._port([]) == "7777"
    assert start._port(["--host", "0.0.0.0", "--port", "7861"]) == "7861"


def test_usable_models_ignores_missing_and_pointer_files(tmp_path, monkeypatch):
    start = _load_start_module()
    monkeypatch.setattr(start, "ROOT", tmp_path)
    monkeypatch.setattr(start, "WEIGHT_MIN_BYTES", 100)
    assert start._usable_models() == []
    for model_id in ("ffn2bit", "strategy_a"):
        model_file = (
            tmp_path / "deploy" / "models" / model_id / "model_packed.safetensors"
        )
        model_file.parent.mkdir(parents=True)
        if model_id == "ffn2bit":
            model_file.write_bytes(b"x" * 101)
        else:
            model_file.write_bytes(b"x" * 50)
    # A clone without LFS has only small pointer files, so neither is usable.
    assert start._usable_models() == ["ffn2bit"]


def test_help_does_not_create_venv(tmp_path, monkeypatch, capsys):
    start = _load_start_module()
    monkeypatch.setattr(start, "ROOT", tmp_path)
    assert start.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "http://127.0.0.1:7860/app" in out
    assert not (tmp_path / ".venv").exists()


def test_windows_launcher_script_exists():
    ps1 = ROOT / "start.ps1"
    assert ps1.is_file()
    text = ps1.read_text(encoding="utf-8")
    assert "start.py" in text
    assert "-3" in text
