"""DER++R: DER++ with a *random-signal* attribution replay term.

Control ablation for DER++A (§4.4).  The attribution target ``a_stored``
is replaced with an isotropic Gaussian of the same dimension.  This
isolates *how much of DER++A's stability gain is merely due to adding a
third regularizer* — independent of whether the target carries semantic
attribution information.

    L_attr =  1 - cos( a(x; theta),  eps ),    eps ~ N(0, I)

If DER++A's stability improvement were an artefact of "more
regularization is better", DER++R would match or beat it; §4.4 shows
it does not, which attributes the gain to the specific semantic content
of the stored attribution vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import ReplaySpec

__all__ = ["DER_PP_R"]


@dataclass(frozen=True, slots=True)
class DER_PP_R(ReplaySpec):
    """DER++ with a random-noise attribution replay target (control)."""

    KEY: ClassVar[str] = "der_pp_r"
    NAME: ClassVar[str] = "DER++R"
    FAMILY: ClassVar[str] = "replay-control"
    CITATION: ClassVar[str] = "This paper, §4.4 control ablation."

    alpha_logits: float = 0.5
    beta_labels: float = 0.5
    gamma_attr: float = 0.5
