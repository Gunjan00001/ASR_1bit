"""Tests for QAT checkpoint weight averaging (soup)."""

from __future__ import annotations

import torch
from safetensors.torch import load_file, save_file

from scripts.soup_qat_checkpoints import soup


def test_soup_averages_float_weights_and_copies_non_float(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for d, scale in ((a, 1.0), (b, 3.0)):
        save_file({
            "w": torch.full((2, 2), scale),
            "steps": torch.tensor([5], dtype=torch.long),
        }, d / "model.safetensors")
        (d / "config.json").write_text('{"x": 1}')
        (d / "checkpoint_manifest.json").write_text('{"layers": {}}')
    out = soup([a, b], tmp_path / "out", [1.0, 1.0])
    avg = load_file(out / "model.safetensors")
    assert torch.allclose(avg["w"], torch.full((2, 2), 2.0))
    assert torch.equal(avg["steps"], torch.tensor([5]))
    assert (out / "config.json").read_text() == '{"x": 1}'
    assert "souped_from" in (out / "checkpoint_manifest.json").read_text()
