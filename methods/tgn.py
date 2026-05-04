"""Temporal Graph Network (TGN) backbone configuration.

All methods in this benchmark share the same TGN backbone (Rossi et al.
2020) so that stability differences come from the *continual-learning*
head, not from the architecture.  This module holds the backbone
hyper-parameters only; the actual PyTorch implementation lives in the
companion research repository (paper App. A, see the README for the
commit hash pinned to the results tables).

The specific numbers below match the paper's Table A.1 configuration,
which was tuned once on the TRACE W_0 validation split and held
constant across datasets and methods for the benchmark run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

__all__ = ["TGN_BACKBONE", "TGNConfig"]


@dataclass(frozen=True, slots=True)
class TGNConfig:
    """Shared TGN backbone hyper-parameters (Table A.1 in the paper)."""

    CITATION: ClassVar[str] = (
        "Rossi et al. 2020, Temporal Graph Networks for Deep Learning on "
        "Dynamic Graphs, ICML-GRL+."
    )

    memory_dim: int = 172
    time_dim: int = 100
    embedding_dim: int = 100
    n_layers: int = 1
    n_heads: int = 2
    dropout: float = 0.1
    #: Number of temporal neighbours sampled per hop.
    n_neighbors: int = 10
    #: Memory update function.  "gru" matches the paper; "rnn" is left
    #: as a reference option for ablations.
    memory_updater: str = "gru"


#: The single instance used as the benchmark's shared backbone.  Each
#: method in :data:`methods.REGISTRY` composes this with its own CL-head
#: hyper-parameters.
TGN_BACKBONE: TGNConfig = TGNConfig()
