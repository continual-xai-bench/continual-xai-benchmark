"""Elastic Weight Consolidation (Kirkpatrick et al. 2017).

Regularizes towards the previous-window parameters by penalizing
changes along directions of high Fisher information::

    L_total = L_task(theta) + (lambda / 2) * sum_i F_i (theta_i - theta_i^*)^2

where ``F`` is the diagonal of the empirical Fisher matrix accumulated
on the previous window(s) and ``theta^*`` are the end-of-previous-window
parameters.  We use the online variant: F is updated by an exponential
moving average across windows rather than stored per-task.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import RegularizerSpec

__all__ = ["EWC"]


@dataclass(frozen=True, slots=True)
class EWC(RegularizerSpec):
    """Diagonal-Fisher quadratic penalty towards the last window's params."""

    KEY: ClassVar[str] = "ewc"
    NAME: ClassVar[str] = "EWC"
    CITATION: ClassVar[str] = (
        "Kirkpatrick et al. 2017, Overcoming catastrophic forgetting in neural networks, PNAS 114(13)."
    )

    importance_lambda: float = 1e3
    fisher_n_samples: int = 2_048
    online_decay: float = 0.9
