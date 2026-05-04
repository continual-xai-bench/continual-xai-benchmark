"""Naive sequential fine-tuning — the vanilla baseline.

The model is optimized on each window's stream with no continual-learning
remedy.  Each window's optimizer step overwrites the last window's
solution as far as the gradient direction allows.  This is the classic
setup for catastrophic forgetting on the *what* head; §4.3 shows it
also induces sharp attribution drift on the *why* head.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from methods.base import MethodSpec

__all__ = ["Naive"]


@dataclass(frozen=True, slots=True)
class Naive(MethodSpec):
    """No CL regularization; vanilla SGD on each window in isolation."""

    KEY: ClassVar[str] = "naive"
    NAME: ClassVar[str] = "Naive"
    FAMILY: ClassVar[str] = "fine-tuning"
    CITATION: ClassVar[str] = (
        "Parisi et al. 2019, Continual Lifelong Learning with Neural Networks: A Review, "
        "Neural Networks 113."
    )
