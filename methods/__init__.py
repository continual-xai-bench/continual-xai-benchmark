"""Continual-learning + XAI methods used in the benchmark.

Each submodule is a **thin interface declaration**: a dataclass capturing
the method's hyper-parameters, the citation, and a short mathematical
description.  The actual training loops (TGN backbone, replay, attribution
losses) live in the companion research repo — see paper App. A for the
commit hash.

This split is deliberate:

* It lets a reader grep ``methods/der_pp_a.py`` for the full definition of
  DER++A without wading through 1,700 lines of training glue.
* It gives future method submissions a narrow contract: subclass one of the
  base classes below and open a PR — the benchmark code in
  :mod:`benchmark` does not need to change.

Every method is identified by the same ``key`` used in :mod:`benchmark.repro`
and in the paper's results tables.
"""

from __future__ import annotations

from typing import Final

from methods.a_gem import A_GEM
from methods.base import MethodSpec, RegularizerSpec, ReplaySpec
from methods.der_pp import DER_PP
from methods.der_pp_a import DER_PP_A
from methods.der_pp_ig import DER_PP_IG
from methods.der_pp_r import DER_PP_R
from methods.ewc import EWC
from methods.mas import MAS
from methods.naive import Naive
from methods.per_window import PerWindow
from methods.si import SI
from methods.static import Static
from methods.tgn import TGN_BACKBONE

# --------------------------------------------------------------------------
# Method registry.  Used by CLI tools and result tables.
# --------------------------------------------------------------------------
REGISTRY: Final[dict[str, type[MethodSpec]]] = {
    "naive": Naive,
    "ewc": EWC,
    "si": SI,
    "mas": MAS,
    "a_gem": A_GEM,
    "der_pp": DER_PP,
    "der_pp_r": DER_PP_R,
    "der_pp_ig": DER_PP_IG,
    "der_pp_a": DER_PP_A,
    "static": Static,
    "per_window": PerWindow,
}


__all__ = [
    "A_GEM",
    "DER_PP",
    "DER_PP_A",
    "DER_PP_IG",
    "DER_PP_R",
    "EWC",
    "MAS",
    "REGISTRY",
    "SI",
    "TGN_BACKBONE",
    "MethodSpec",
    "Naive",
    "PerWindow",
    "RegularizerSpec",
    "ReplaySpec",
    "Static",
]
