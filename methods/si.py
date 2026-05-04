"""Synaptic Intelligence (Zenke, Poole & Ganguli 2017).

Accumulates a per-parameter importance ``omega`` *during* training as
the path integral of the gradient times the parameter update::

    omega_i  =  sum_t  -g_i^{(t)} * (theta_i^{(t+1)} - theta_i^{(t)})

At window boundaries, the normalised importance

    Omega_i = sum_task  omega_i / ( (Delta theta_i)^2 + xi )

is frozen and used as the quadratic-penalty weight for the next window.
The damping constant ``xi`` guards against division by zero when the
parameter range ``Delta`` is tiny.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import RegularizerSpec

__all__ = ["SI"]


@dataclass(frozen=True, slots=True)
class SI(RegularizerSpec):
    """Path-integral importance + quadratic penalty."""

    KEY: ClassVar[str] = "si"
    NAME: ClassVar[str] = "SI"
    CITATION: ClassVar[str] = (
        "Zenke, Poole & Ganguli 2017, Continual Learning Through Synaptic Intelligence, ICML."
    )

    importance_lambda: float = 1.0
    damping_xi: float = 1e-3
