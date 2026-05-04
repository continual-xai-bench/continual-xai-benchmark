"""Base dataclasses for method specifications.

Every method in the benchmark is a :class:`MethodSpec` subclass.  The spec
holds hyper-parameters + a citation + a pointer to the reference training
loop; it does NOT itself train.  That separation lets us freeze the
hyper-parameter table in the paper and still iterate on implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

__all__ = ["MethodSpec", "RegularizerSpec", "ReplaySpec"]


@dataclass(frozen=True, slots=True)
class MethodSpec:
    """Generic method descriptor.

    Subclasses set the class-level ``KEY`` and ``CITATION`` and override the
    ``hparams`` dict as needed.
    """

    KEY: ClassVar[str] = "base"
    NAME: ClassVar[str] = "Base"
    CITATION: ClassVar[str] = ""
    FAMILY: ClassVar[str] = "continual-learning"

    lr: float = 1e-3
    batch_size: int = 1024
    epochs_per_window: int = 3
    seed: int = 42
    hparams: dict[str, float] = field(default_factory=dict)

    def describe(self) -> str:
        """One-line textual summary for logs."""
        extras = ", ".join(f"{k}={v}" for k, v in self.hparams.items())
        return f"{self.NAME}(lr={self.lr}, bs={self.batch_size}, {extras})"


@dataclass(frozen=True, slots=True)
class ReplaySpec(MethodSpec):
    """Method that uses an episodic replay buffer."""

    FAMILY: ClassVar[str] = "replay"

    buffer_size: int = 2_048
    replay_batch_size: int = 256


@dataclass(frozen=True, slots=True)
class RegularizerSpec(MethodSpec):
    """Method that uses a parameter-importance regularizer."""

    FAMILY: ClassVar[str] = "regularizer"

    importance_lambda: float = 1e-3
