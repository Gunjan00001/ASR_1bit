"""Figure builders, split by research question.

Each module exposes ``fig_*`` functions that take a :class:`~asr1bit.viz.data.Dataset`
and return ``(figure, metadata)``.  Rendering and saving live in
``asr1bit.viz.build`` so the same figure can be generated into a test
directory without touching ``docs/figures``.
"""

from __future__ import annotations

__all__ = [
    "comparison",
    "compression",
    "decision",
    "history",
    "runtime",
    "sensitivity",
    "size",
    "training",
]
