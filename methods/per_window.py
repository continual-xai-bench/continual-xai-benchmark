"""Per-window: train from scratch each window.

Previously named "Oracle" in v1; renamed in v2 to remove the
positive-sounding connotation — it is **not** an upper bound on what
continual learning can achieve, because it deliberately throws away all
cross-window knowledge.

Per-window re-initialises the model at every window boundary and trains
on that window's data only.  It isolates the **intrinsic** stream
signal: any attribution similarity between its ``W_k`` and ``W_{k+1}``
explanations is pure input-distribution continuity with zero cross-
window parameter coupling.

Role: the **null model** for attribution stability.  A method that is
merely as stable as Per-window is not transferring any attribution
knowledge from one window to the next.  The paired Wilcoxon test in
§4.3 uses Per-window as one of the four non-adaptive references
against which every adaptive method is compared.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import MethodSpec

__all__ = ["PerWindow"]


@dataclass(frozen=True, slots=True)
class PerWindow(MethodSpec):
    """Train from scratch each window; null model for stability."""

    KEY: ClassVar[str] = "per_window"
    NAME: ClassVar[str] = "Per-window"
    FAMILY: ClassVar[str] = "control"
    CITATION: ClassVar[str] = "This paper, §4.2 control baselines."
