"""Attribution-mass M and the M* degeneracy filter.

A method's attribution vector at an anchor can appear *stable* in cosine
angle while degenerating toward a near-zero mass — in that regime the
stability metric S is numerically undefined (we return 0; see
:mod:`benchmark.anchors`) but the method looks falsely competitive once the
zero is excluded.  To guard against this, the benchmark defines an
**attribution-mass** scalar

.. math::

    M = \\frac{1}{|\\mathcal{A}|} \\sum_{i \\in \\mathcal{A}} \\|a_i\\|_2

and a **pre-specified degeneracy threshold**

.. math::

    M^{*} = 0.5 \\cdot M_{\\text{static}}

where ``M_static`` is the attribution mass of the *Static* baseline (no
continual updates) on the same anchor set.  A method with ``M < M*`` is
flagged as *degenerate* and its stability value is reported with a dagger
in the paper tables; it cannot be claimed as the winning method.

The threshold factor ``0.5`` is fixed *before* seeing any adaptive method's
results — it is the paper-pinned decision boundary.  See §3 of the paper
for the derivation and §Appendix D for sensitivity analysis.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "MASS_THRESHOLD_FACTOR",
    "DegeneracyVerdict",
    "attribution_mass",
    "degeneracy_threshold",
    "is_degenerate",
    "verdict",
]


#: Pre-specified ``M*`` factor (see paper §3).  Changing this invalidates the
#: headline numbers.
MASS_THRESHOLD_FACTOR: float = 0.5


def attribution_mass(attributions: Iterable[np.ndarray]) -> float:
    """Mean L2 norm of attribution vectors across an anchor set.

    Parameters
    ----------
    attributions:
        Iterable of per-anchor attribution vectors.  Each vector is flattened
        before the norm is taken; empty iterables return ``0.0``.
    """
    norms: list[float] = []
    for vec in attributions:
        v = np.asarray(vec, dtype=np.float64).ravel()
        if v.size == 0:
            continue
        norms.append(float(np.linalg.norm(v)))
    if not norms:
        return 0.0
    return float(np.mean(norms))


def degeneracy_threshold(
    m_static: float, *, factor: float = MASS_THRESHOLD_FACTOR
) -> float:
    """Return ``M* = factor * m_static`` (default factor 0.5).

    ``m_static`` is the :func:`attribution_mass` of the *Static* baseline on
    the same dataset and anchor set — NOT cached; callers must compute it
    from their own run to keep the pipeline auditable.
    """
    if m_static < 0:
        raise ValueError(f"m_static must be ≥ 0, got {m_static!r}")
    if factor <= 0:
        raise ValueError(f"factor must be positive, got {factor!r}")
    return float(factor * m_static)


def is_degenerate(m_method: float, m_star: float) -> bool:
    """Return ``True`` when ``m_method < m_star``."""
    return float(m_method) < float(m_star)


@dataclass(frozen=True, slots=True)
class DegeneracyVerdict:
    """Structured verdict for one (method, dataset) cell."""

    method: str
    m_method: float
    m_star: float
    degenerate: bool

    def as_row(self) -> dict[str, object]:
        return {
            "method": self.method,
            "M": round(self.m_method, 6),
            "M_star": round(self.m_star, 6),
            "degenerate": self.degenerate,
        }


def verdict(
    methods: Mapping[str, float] | Sequence[tuple[str, float]],
    m_static: float,
    *,
    factor: float = MASS_THRESHOLD_FACTOR,
) -> list[DegeneracyVerdict]:
    """Apply the M* rule to a batch of methods.

    Parameters
    ----------
    methods:
        Mapping ``method_name -> M_method`` (or a sequence of pairs).
    m_static:
        Attribution mass of the Static baseline on the same data.
    factor:
        Override the default 0.5 factor only for sensitivity studies.

    Returns
    -------
    List of :class:`DegeneracyVerdict`, one per method, in input order.
    """
    m_star = degeneracy_threshold(m_static, factor=factor)
    items = methods.items() if isinstance(methods, Mapping) else methods
    return [
        DegeneracyVerdict(
            method=name,
            m_method=float(m),
            m_star=m_star,
            degenerate=is_degenerate(m, m_star),
        )
        for name, m in items
    ]
