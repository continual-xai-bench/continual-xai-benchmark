"""DER++IG: DER++ with an Integrated-Gradients attribution replay term.

Same recipe as DER++A but the stored attribution ``a_stored`` is computed
with Integrated Gradients (Sundararajan, Taly & Yan 2017) rather than
the faster local-gradient approximation.  Included to show that the
attribution-consistency signal is **explainer-family-stable**, not an
artefact of one specific attributor::

    a^{IG}(x) = (x - x_0) * integral_{alpha=0}^{1} d f(x_0 + alpha (x - x_0)) / d x  d alpha
    L_attr    = 1 - cos( a^{IG}_current,  a^{IG}_stored )

In practice the integral is Riemann-approximated with ``ig_steps``
evenly-spaced interpolations between the baseline ``x_0`` (zero edge
features) and the edge of interest ``x``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import ReplaySpec

__all__ = ["DER_PP_IG"]


@dataclass(frozen=True, slots=True)
class DER_PP_IG(ReplaySpec):
    """DER++ + Integrated-Gradients attribution consistency replay."""

    KEY: ClassVar[str] = "der_pp_ig"
    NAME: ClassVar[str] = "DER++IG"
    FAMILY: ClassVar[str] = "replay-attribution"
    CITATION: ClassVar[str] = (
        "This paper, §4.4 attribution-family ablation.  "
        "IG: Sundararajan, Taly & Yan 2017, Axiomatic Attribution for Deep Networks, ICML."
    )

    alpha_logits: float = 0.5
    beta_labels: float = 0.5
    gamma_attr: float = 0.5
    ig_steps: int = 16
