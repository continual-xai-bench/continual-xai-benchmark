"""DER++A: Attribution-Consistency Replay (**this paper**).

Extends DER++ with a third, *fully differentiable* regularizer that
penalises cosine drift of the per-edge attribution vector between the
current and the stored model::

    L_attr = 1 - cos( a(x; theta),  a(x; theta_stored) )

where ``a`` is the local-gradient attribution of the edge-type logits
with respect to the edge's feature vector.  Combined with the DER++
logits distillation (``alpha``) and hard-label replay (``beta``), this
keeps the *why* aligned even when the *what* head is forced to track
concept drift::

    L_total = L_task + alpha L_logits + beta L_CE + gamma L_attr

See §3.2 for the derivation and §4.3 for the attribution-only ablation
(``alpha = beta = 0``, ``gamma > 0``) that isolates the attribution
term's contribution, and §4.4 for the DER++IG / DER++R ablations that
isolate the role of the attribution-family choice and the role of the
semantic content of the stored target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import ReplaySpec

__all__ = ["DER_PP_A"]


@dataclass(frozen=True, slots=True)
class DER_PP_A(ReplaySpec):
    """DER++ + attribution-consistency cosine replay (proposed)."""

    KEY: ClassVar[str] = "der_pp_a"
    NAME: ClassVar[str] = "DER++A"
    FAMILY: ClassVar[str] = "replay-attribution"
    CITATION: ClassVar[str] = "This paper (proposed method)."

    alpha_logits: float = 0.5
    beta_labels: float = 0.5
    gamma_attr: float = 0.5
