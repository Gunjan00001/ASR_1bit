"""Compare decoding interventions on the validation split.

Reports ordinary WER/CER, raw-vs-policy WER, LSP loop truncations, and
detector-positive loop rate together. This is a dev-selection table; it does
not promote an intervention by itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from analyze_base3_loops import _loop


def load(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    condition = payload["conditions"]["quantized"]
    hypotheses = condition["hypotheses"]
    loops = sum(_loop(hypothesis) is not None for hypothesis in hypotheses)
    return {
        "file": str(path),
        "config": payload["config"],
        "split": payload.get("split", "test"),
        "n": payload["n"],
        "wer": condition["wer"],
        "cer": condition["cer"],
        "wer_raw": condition.get("lsp", {}).get("wer_raw"),
        "lsp_loop_truncations": condition.get("lsp", {}).get("loop_truncations"),
        "lsp_revisions": condition.get("lsp", {}).get("revisions"),
        "detector_loops": loops,
        "detector_loop_rate": loops / max(1, len(hypotheses)),
        "rtf": condition.get("rtf_decode"),
        "wall_sec": condition.get("wall_sec"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("artifacts/stage1"),
        help="Directory containing base3_loop_interventions_{clean,other}.",
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/stage1/base3_loop_intervention_summary.json"))
    args = parser.parse_args()

    rows = []
    for config in ("clean", "other"):
        directory = args.root / f"base3_loop_interventions_{config}"
        base = load(directory / f"base_{config}.json")
        names = ["base", "rep1.1", "rep1.2", "ngram4", "ngram3"]
        for name in names:
            item = load(directory / f"{name}_{config}.json")
            if item is None:
                continue
            item["intervention"] = name
            if base is not None and name != "base":
                item["wer_delta_vs_base"] = item["wer"] - base["wer"]
                item["cer_delta_vs_base"] = item["cer"] - base["cer"]
                item["loop_delta_vs_base"] = (
                    item["detector_loops"] - base["detector_loops"]
                )
                item["truncation_delta_vs_base"] = (
                    item["lsp_loop_truncations"] - base["lsp_loop_truncations"]
                )
            rows.append(item)

    result = {
        "experiment": "base3_loop_intervention_summary",
        "split": "validation",
        "rows": rows,
        "selection_rule": (
            "A candidate must reduce loop rate/truncations on both clean and "
            "other without unacceptable WER/CER regression; a loop-only win is "
            "not sufficient. No row is promoted from this dev table alone."
        ),
        "note": "Dev-only selection. Final test confirmation is a separate run.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(
            f"{row['config']:5s} {row['intervention']:7s} "
            f"WER {row['wer']:7.3f} CER {row['cer']:7.3f} "
            f"raw {row['wer_raw']:7.3f} "
            f"trunc {row['lsp_loop_truncations']:3d} "
            f"loops {row['detector_loops']:3d} "
            f"dWER {row.get('wer_delta_vs_base', 0.0):+7.3f}"
        )
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
