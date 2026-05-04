"""Held-out anchor sets + cross-checkpoint attribution-stability metric.

An *anchor* is a fixed, held-out edge on which a method's attribution vector
(``grad*input`` or IG) is recomputed after every continual-learning window.
The benchmark then measures how much those attribution vectors rotate between
consecutive checkpoints using cosine similarity:

.. math::

    S_i^{(t \\to t+1)} = \\frac{\\langle a_i^{(t)}, a_i^{(t+1)} \\rangle}
                              {\\|a_i^{(t)}\\| \\, \\|a_i^{(t+1)}\\|}

The reported stability ``S = mean_i(S_i)`` lives in ``[-1, 1]`` and has a
natural ceiling of ``1`` (identical attribution) and a sharp drop when an
update overwrites the old feature-importance pattern (``≈ 0``).

The module provides:

* :class:`Anchor` — a single held-out edge with schema-stable fields.
* :class:`AnchorSet` — a dataset of anchors with JSON round-trip.
* :func:`cosine_stability` — pairwise cosine similarity for attribution vectors.
* :func:`mean_stability` — mean S across an anchor set.
* :func:`load_anchors` / :func:`save_anchors` — JSON I/O helpers.

The attribution vectors themselves are model-dependent and are NOT shipped; they
are regenerated from saved checkpoints by :mod:`benchmark.repro`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "EXPECTED_SIZES",
    "Anchor",
    "AnchorSet",
    "cosine_stability",
    "load_anchors",
    "mean_stability",
    "save_anchors",
]


# Paper-pinned anchor counts.  If a loaded JSON disagrees with these,
# :class:`AnchorSet` raises a :class:`ValueError` — the numeric stability
# thresholds in the paper are calibrated against exactly these sizes.
EXPECTED_SIZES: Mapping[str, int] = {
    "trace": 412,
    "theia": 424,
    "cicids": 500,
}


@dataclass(frozen=True, slots=True)
class Anchor:
    """One held-out anchor edge.

    Attributes
    ----------
    edge_id:
        Integer edge index into the preprocessed dataset (ProvCTDG parquet for
        DARPA-TC; flow-table parquet for CICIDS).
    window_idx:
        1-indexed continual-learning window, in ``[1, 5]`` under the default
        protocol.  Defines at which window the anchor becomes *eligible*;
        attribution is recomputed at every subsequent window.
    label:
        Binary ``0`` (benign) / ``1`` (attack) — assigned by the upstream
        dataset.  Kept for stratification and reporting; never used to train.
    edge_type:
        Schema-level edge type.  For DARPA-TC one of the ~10 provenance
        relations; for CICIDS a protocol*direction string (``tcp_in`` etc.).
    """

    edge_id: int
    window_idx: int
    label: int
    edge_type: str

    # ----- schema guards -----
    def __post_init__(self) -> None:
        if self.window_idx < 1 or self.window_idx > 5:
            raise ValueError(
                f"window_idx out of protocol range [1, 5]: {self.window_idx}"
            )
        if self.label not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {self.label!r}")
        if self.edge_id < 0:
            raise ValueError(f"edge_id must be non-negative, got {self.edge_id}")


class AnchorSet:
    """A held-out anchor set for one of {trace, theia, cicids}.

    Parameters
    ----------
    dataset:
        Dataset identifier; one of the keys of :data:`EXPECTED_SIZES`.
    anchors:
        Iterable of :class:`Anchor` instances.

    Examples
    --------
    Round-trip a set through JSON:

    >>> a = AnchorSet("trace", [Anchor(0, 2, 1, "read")])  # doctest: +SKIP
    >>> a.to_json()  # doctest: +SKIP
    '[{"edge_id": 0, "window_idx": 2, "label": 1, "edge_type": "read"}]'
    """

    def __init__(self, dataset: str, anchors: Iterable[Anchor]) -> None:
        dataset = dataset.lower()
        if dataset not in EXPECTED_SIZES:
            raise ValueError(
                f"Unknown dataset {dataset!r}; expected one of "
                f"{sorted(EXPECTED_SIZES)}"
            )
        self.dataset = dataset
        self.anchors: list[Anchor] = list(anchors)

    # ----- sequence protocol -----
    def __len__(self) -> int:
        return len(self.anchors)

    def __iter__(self):
        return iter(self.anchors)

    def __getitem__(self, idx: int) -> Anchor:
        return self.anchors[idx]

    def __repr__(self) -> str:
        return f"AnchorSet(dataset={self.dataset!r}, n={len(self)})"

    # ----- schema checks -----
    def validate(self, strict: bool = True) -> None:
        """Raise if the set violates schema invariants.

        The uniqueness check on ``edge_id`` is always hard (there is no
        prototyping regime in which duplicate anchors are acceptable).
        The size check is hard under ``strict=True`` (the paper-pinned
        default) and downgrades to a :class:`RuntimeWarning` when
        ``strict=False`` — useful when iterating on a subset.
        """
        import warnings

        ids = [a.edge_id for a in self.anchors]
        if len(set(ids)) != len(ids):
            raise ValueError("anchor edge_ids are not unique")

        expected = EXPECTED_SIZES[self.dataset]
        if len(self) != expected:
            msg = (
                f"AnchorSet({self.dataset!r}) has {len(self)} anchors, "
                f"paper expects {expected}"
            )
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    # ----- JSON I/O -----
    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps([asdict(a) for a in self.anchors], indent=indent)

    @classmethod
    def from_json(cls, dataset: str, payload: str | bytes) -> AnchorSet:
        raw: list[dict[str, Any]] = json.loads(payload)
        return cls(dataset, [Anchor(**row) for row in raw])


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def load_anchors(path: str | Path, dataset: str | None = None) -> AnchorSet:
    """Load an anchor JSON file.

    If ``dataset`` is omitted, it is inferred from the filename
    (``anchors-<dataset>.json``).
    """
    path = Path(path)
    if dataset is None:
        stem = path.stem.lower()
        prefix = "anchors-"
        if not stem.startswith(prefix):
            raise ValueError(
                f"Cannot infer dataset from {path.name!r}; expected "
                f"'anchors-<dataset>.json' or explicit dataset= argument"
            )
        dataset = stem[len(prefix):]
    return AnchorSet.from_json(dataset, path.read_bytes())


def save_anchors(anchor_set: AnchorSet, path: str | Path) -> Path:
    """Write ``anchor_set`` to ``path`` as pretty-printed JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(anchor_set.to_json(indent=2) + "\n")
    return path


# ---------------------------------------------------------------------------
# Stability metric
# ---------------------------------------------------------------------------
def cosine_stability(a: np.ndarray, b: np.ndarray, *, eps: float = 1e-12) -> float:
    """Cosine similarity between two attribution vectors.

    Returns ``0.0`` when either vector has norm below ``eps`` — this matches
    the convention in the paper (an "empty" attribution has no directional
    signal to preserve) and prevents NaN propagation in ``mean_stability``.

    Vectors are automatically flattened and zero-padded to the longer length
    so the function tolerates minor schema drift across checkpoints.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n = max(a.size, b.size)
    if a.size < n:
        a = np.pad(a, (0, n - a.size))
    if b.size < n:
        b = np.pad(b, (0, n - b.size))
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def mean_stability(
    attributions_t: Sequence[tuple[int, np.ndarray]],
    attributions_t1: Sequence[tuple[int, np.ndarray]],
) -> dict[str, Any]:
    """Cross-checkpoint stability S on an anchor set.

    Parameters
    ----------
    attributions_t, attributions_t1:
        Sequences of ``(anchor_edge_id, attribution_vector)`` pairs at
        consecutive windows ``t`` and ``t+1``.

    Returns
    -------
    dict with keys:

    * ``mean_stability`` — mean cosine similarity across common anchors.
    * ``per_anchor`` — ``dict[int, float]`` of per-anchor similarities,
      sorted by edge id for deterministic output.
    * ``n_common`` — number of anchors present in both inputs.

    Notes
    -----
    Only anchors appearing in BOTH checkpoints contribute.  This matches the
    paper's protocol; anchors that fall out of a model's receptive field
    between windows are handled by the receptive-field-anchored variant
    described in Appendix F of the paper (not implemented here).
    """
    map_t = {aid: vec for aid, vec in attributions_t}
    map_t1 = {aid: vec for aid, vec in attributions_t1}
    common = sorted(set(map_t) & set(map_t1))

    if not common:
        return {"mean_stability": 0.0, "per_anchor": {}, "n_common": 0}

    per_anchor: dict[int, float] = {
        aid: cosine_stability(map_t[aid], map_t1[aid]) for aid in common
    }
    return {
        "mean_stability": float(np.mean(list(per_anchor.values()))),
        "per_anchor": per_anchor,
        "n_common": len(common),
    }
