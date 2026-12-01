"""Smoke tests that every figure renders from the committed artifacts."""

from __future__ import annotations

import json

import matplotlib
import pytest
from matplotlib import image as mpimg

from asr1bit.viz.build import FIGURES, build_all

EXPECTED = [
    "01_experiment_comparison",
    "02_accuracy_vs_size",
    "03_split_tradeoff",
    "04_delta_vs_baseline",
    "05_quantization_compression",
    "06_training_stability",
    "07_streaming_runtime",
    "08_research_decision",
    "09_layer_sensitivity",
    "10_streaming_recipe_history",
]


def test_figure_registry_matches_expected_set() -> None:
    assert list(FIGURES) == EXPECTED


def test_build_all_renders_and_writes_manifest(tmp_path) -> None:
    manifest = build_all(tmp_path, dpi=80)
    assert manifest["promotion"] == "NONE"
    assert manifest["best_clean"] == "baseline"
    assert manifest["best_other"] == "ct25"
    assert manifest["best_joint"] is None
    assert manifest["baseline"]["clean"] == pytest.approx(15.148305084745765, abs=1e-9)
    assert manifest["baseline"]["other"] == pytest.approx(18.977272727272727, abs=1e-9)
    assert len(manifest["figures"]) == len(EXPECTED)
    assert len(manifest["retired"]) == 8
    assert any("100-utt" in item for item in manifest["missing"])

    for stem in EXPECTED:
        path = tmp_path / f"{stem}.png"
        assert path.exists(), stem
        assert path.stat().st_size > 10_000, stem
        image = mpimg.imread(path)
        assert image.ndim == 3
        assert image.shape[0] > 350 and image.shape[1] > 500, stem
        # A blank canvas would be ~1.0; all figures contain ink.
        assert float(image[..., :3].mean()) < 0.995, stem

    manifest_path = tmp_path / "manifest.json"
    assert manifest_path.exists()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["generated_by"] == "scripts/make_plots.py"
    assert [item["file"] for item in payload["figures"]] == [f"{stem}.png" for stem in EXPECTED]
    assert payload["figures"][0]["question"] == "A"
    assert payload["figures"][-1]["question"] == "history"
    assert payload["protocol"].startswith("Qwen3-ASR official prefix algorithm")
    assert payload["gate"] == {"clean": 3.74, "other": 6.11}


def test_build_all_can_render_one_figure(tmp_path) -> None:
    manifest = build_all(tmp_path, dpi=60, only=["08_research_decision"])
    assert len(manifest["figures"]) == 1
    assert manifest["figures"][0]["file"] == "08_research_decision.png"
    assert (tmp_path / "08_research_decision.png").exists()
    assert not (tmp_path / "01_experiment_comparison.png").exists()
    # Matplotlib is configured for non-interactive rendering by the build.
    assert matplotlib.get_backend().lower() not in {"tkagg", "qtagg", "macosx"}
