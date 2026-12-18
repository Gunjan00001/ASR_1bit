"""Evaluate the pre-set robustness gates from a robustness result JSON.

Accepts either the streaming harness artifact (results/robustness_dev*.json)
or the fast screening artifact (results/fast_robustness_*.json). Prints ratios
and pass/fail per model for the gates documented in docs/ROBUSTNESS.md:

- clean <= 2.60% WER
- white10, babble10 <= 1.5 x clean
- white5, babble5 <= 2.0 x clean
- reverb03 <= 1.5 x clean
- telephone8k <= clean + 0.5 pp

Missing conditions are reported as not evaluated (never silently passed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate_gates(conditions: dict) -> dict:
    clean = float(conditions["clean"]["final_wer"])
    rows = {}
    clean_ok = clean <= 0.026
    rows["clean<=2.60%"] = {"value": clean, "threshold": 0.026, "pass": clean_ok}
    for name, limit in (("white10", 1.5), ("babble10", 1.5),
                        ("white5", 2.0), ("babble5", 2.0), ("reverb03", 1.5)):
        if name not in conditions:
            rows[f"{name}<={limit}x_clean"] = {"value": None, "threshold": clean * limit,
                                               "ratio": None, "pass": False,
                                               "missing": True}
            continue
        wer = float(conditions[name]["final_wer"])
        ratio = wer / clean if clean > 0 else float("inf")
        rows[f"{name}<={limit}x_clean"] = {
            "value": wer, "ratio": ratio, "threshold": clean * limit,
            "pass": ratio <= limit,
        }
    if "telephone8k" in conditions:
        tel = float(conditions["telephone8k"]["final_wer"])
        delta = tel - clean
        rows["telephone8k<=+0.5pp"] = {
            "value": tel, "delta_pp": 100.0 * delta, "pass": delta <= 0.005,
        }
    else:
        rows["telephone8k<=+0.5pp"] = {"value": None, "pass": False, "missing": True}
    return {"clean_wer": clean, "gates": rows,
            "all_pass": all(v["pass"] for v in rows.values())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.input).read_text())
    for model_id, entry in data["models"].items():
        result = evaluate_gates(entry["conditions"])
        print(f"{model_id}: clean {100 * result['clean_wer']:.3f}% "
              f"all_pass={result['all_pass']}")
        for name, gate in result["gates"].items():
            if gate.get("missing"):
                print(f"  {name:<26} MISSING -> fail")
            elif "ratio" in gate:
                print(f"  {name:<26} value={100 * gate['value']:6.2f}% "
                      f"ratio={gate['ratio']:.2f}x pass={gate['pass']}")
            elif "delta_pp" in gate:
                print(f"  {name:<26} value={100 * gate['value']:6.2f}% "
                      f"delta={gate['delta_pp']:+.2f}pp pass={gate['pass']}")
            else:
                print(f"  {name:<26} value={100 * gate['value']:6.2f}% pass={gate['pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
