"""Dark Experience Replay++ (Buzzega et al. 2020).

At every step, sample a replay mini-batch ``(x_b, y_b, z_b)`` from the
reservoir buffer (where ``z_b`` is the *logits* stored at insertion
time) and minimise::

    L_total =  L_task(x, y; theta)
             + alpha * || f(x_b; theta) - z_b ||^2         (dark-knowledge)
             + beta  * CE( f(x_b; theta), y_b )            (hard-label)

The two coefficients decouple the *dark-knowledge* distillation from
the hard-label replay, which is why DER++ is strictly more expressive
than vanilla experience replay on non-iid streams.  It is the
strongest published replay baseline against which DER++A is compared
in §4.3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import ReplaySpec

__all__ = ["DER_PP"]


@dataclass(frozen=True, slots=True)
class DER_PP(ReplaySpec):
    """Dark-knowledge + hard-label replay."""

    KEY: ClassVar[str] = "der_pp"
    NAME: ClassVar[str] = "DER++"
    CITATION: ClassVar[str] = (
        "Buzzega et al. 2020, Dark Experience for General Continual Learning: "
        "a Strong, Simple Baseline, NeurIPS."
    )

    alpha_logits: float = 0.5
    beta_labels: float = 0.5
