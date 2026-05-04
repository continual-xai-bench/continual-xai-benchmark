"""Continual-XAI Benchmark — attribution-stability evaluation for temporal graphs.

Public API
----------

* :mod:`benchmark.anchors` — anchor-set loader + cross-checkpoint stability S.
* :mod:`benchmark.degeneracy` — attribution-mass M and M* degeneracy filter.
* :mod:`benchmark.stats` — paired Wilcoxon, bootstrap CIs, Friedman, rank-biserial.
* :mod:`benchmark.download_anchors` — fetch anchor JSONs from HuggingFace.
* :mod:`benchmark.repro` — end-to-end reproduction CLI (requires trained checkpoints).

The benchmark is content-addressed: every table, figure, and numeric claim in
the accompanying paper can be regenerated from the anchor JSONs + archived
result tables on HuggingFace, without rerunning GPU-bound training.
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "anchors",
    "degeneracy",
    "download_anchors",
    "stats",
]
