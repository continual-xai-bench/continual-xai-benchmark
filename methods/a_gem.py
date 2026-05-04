"""Averaged Gradient Episodic Memory (Chaudhry et al. 2019).

Projects the current gradient onto the half-space where the *average*
loss on an episodic replay buffer does not increase::

    if  g . g_ref  >=  0:     g_new = g
    else:                     g_new = g - (g . g_ref / g_ref . g_ref) * g_ref

Unlike GEM (Lopez-Paz & Ranzato 2017), A-GEM uses a single averaged
reference gradient computed once per step from a random sub-sample of
the replay buffer, which makes each step O(1) in the buffer size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import ReplaySpec

__all__ = ["A_GEM"]


@dataclass(frozen=True, slots=True)
class A_GEM(ReplaySpec):
    """Single-reference gradient projection replay."""

    KEY: ClassVar[str] = "a_gem"
    NAME: ClassVar[str] = "A-GEM"
    CITATION: ClassVar[str] = (
        "Chaudhry et al. 2019, Efficient Lifelong Learning with A-GEM, ICLR."
    )
