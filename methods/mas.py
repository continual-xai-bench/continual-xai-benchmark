"""Memory-Aware Synapses (Aljundi et al. 2018).

Computes per-parameter importance ``Omega`` as the expected gradient
magnitude of the *output* function, not the loss::

    Omega_i = E_x [ || d ||f(x; theta)||_2^2 / d theta_i || ]

This makes MAS **unsupervised** and compatible with unlabeled streams,
which is why we include it alongside EWC/SI in Table 1: it probes the
same regularizer family without relying on ground-truth labels for
importance estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import RegularizerSpec

__all__ = ["MAS"]


@dataclass(frozen=True, slots=True)
class MAS(RegularizerSpec):
    """Unsupervised output-gradient importance + quadratic penalty."""

    KEY: ClassVar[str] = "mas"
    NAME: ClassVar[str] = "MAS"
    CITATION: ClassVar[str] = (
        "Aljundi et al. 2018, Memory Aware Synapses: Learning what (not) to forget, ECCV."
    )

    importance_lambda: float = 1.0
    importance_n_samples: int = 2_048
