"""Regenerate every research figure from the committed experiment artifacts.

The plotting logic lives in ``src/asr1bit/viz``; this script is only the CLI.
It validates the CSV/JSON records before writing anything, then writes the
PNGs and a manifest under ``docs/figures``.

Usage::

    PYTHONPATH=src python scripts/make_plots.py
    PYTHONPATH=src python scripts/make_plots.py --only 01_experiment_comparison
    PYTHONPATH=src python scripts/make_plots.py --out-dir /tmp/figures --dpi 120
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from asr1bit.viz.build import FIGURES, build_all


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "docs" / "figures",
        help="Output directory (default: docs/figures).",
    )
    parser.add_argument("--dpi", type=int, default=220, help="Raster DPI (default: 220).")
    parser.add_argument(
        "--only",
        action="append",
        choices=sorted(FIGURES),
        default=None,
        help="Render only this figure (repeatable).",
    )
    parser.add_argument(
        "--formats",
        default="png",
        help="Comma-separated formats, e.g. png or png,pdf (default: png).",
    )
    args = parser.parse_args()
    formats = tuple(part.strip() for part in args.formats.split(",") if part.strip())
    build_all(args.out_dir, dpi=args.dpi, only=args.only, formats=formats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
