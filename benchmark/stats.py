"""Statistical protocol for the benchmark.

Implements the exact tests and estimators used to produce the paper tables:

* :func:`paired_wilcoxon` — paired two-sided signed-rank test.
* :func:`paired_bootstrap_ci` — paired bootstrap 95 % CI on mean difference.
* :func:`hodges_lehmann` — median of pairwise Walsh averages (location shift).
* :func:`rank_biserial` — matched-pairs rank-biserial effect size.
* :func:`bonferroni_threshold` — ``alpha / n`` family-wise correction.
* :func:`friedman_omnibus` — Friedman χ² across ``k`` methods.
* :func:`pairwise_report` — one method vs. every other; returns a DataFrame.

The seeds-by-method pivot is the canonical input: ``rows = seeds``,
``columns = method``, ``values = metric (e.g. stability S or M)``.

All functions are deterministic under a fixed ``random_state``; defaults
reproduce the exact numbers in the paper tables (``random_state=42``,
``n_bootstrap=10_000``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import bootstrap, friedmanchisquare, wilcoxon

__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "CONFIDENCE_LEVEL",
    "FriedmanResult",
    "PairwiseResult",
    "bonferroni_threshold",
    "friedman_omnibus",
    "hodges_lehmann",
    "main",
    "paired_bootstrap_ci",
    "paired_wilcoxon",
    "pairwise_report",
    "rank_biserial",
]


#: Paper-pinned defaults; override only for sensitivity analyses.
BOOTSTRAP_RESAMPLES: int = 10_000
CONFIDENCE_LEVEL: float = 0.95


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
def _align(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Coerce to 1-D float64 arrays of the same length, dropping paired NaN."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError(
            f"paired samples must have equal length; got {a.size} and {b.size}"
        )
    mask = ~(np.isnan(a) | np.isnan(b))
    return a[mask], b[mask]


def paired_wilcoxon(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> tuple[float, float]:
    """Paired Wilcoxon signed-rank test (two-sided, ``zero_method='wilcox'``).

    Returns ``(statistic, p_value)``.  Raises :class:`ValueError` when fewer
    than six non-zero paired differences survive (scipy's minimum for a
    meaningful exact test); callers should handle this explicitly rather than
    silently returning NaN.
    """
    a, b = _align(a, b)
    nz = (a - b) != 0
    if nz.sum() < 6:
        raise ValueError(
            f"fewer than 6 non-zero paired differences ({int(nz.sum())}); "
            "Wilcoxon test is not defined"
        )
    stat, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return float(stat), float(p)


def paired_bootstrap_ci(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
    confidence_level: float = CONFIDENCE_LEVEL,
    random_state: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap on ``(a - b)``.

    Returns ``(mean_diff, ci_low, ci_high)`` at the requested confidence level.

    Uses ``scipy.stats.bootstrap`` with the *percentile* method on the paired
    differences — exactly the protocol used by ``analyze_v6_round3.py`` that
    produced ``tables/pairwise_summary.tex``.
    """
    a, b = _align(a, b)
    diff = a - b
    if diff.size < 3:
        raise ValueError(
            f"paired bootstrap needs ≥ 3 pairs; got {diff.size}"
        )
    res = bootstrap(
        (diff,),
        np.mean,
        n_resamples=n_bootstrap,
        confidence_level=confidence_level,
        method="percentile",
        random_state=random_state,
    )
    return (
        float(np.mean(diff)),
        float(res.confidence_interval.low),
        float(res.confidence_interval.high),
    )


def hodges_lehmann(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> float:
    """Hodges–Lehmann estimator of the location shift ``median(a - b)``.

    Computed as the median of the Walsh averages of the paired differences:

        HL = median({ (d_i + d_j) / 2 : 1 ≤ i ≤ j ≤ n, d = a - b }).

    Robust to outliers; complements the parametric mean difference.
    """
    a, b = _align(a, b)
    d = a - b
    if d.size == 0:
        return float("nan")
    walsh = (d[:, None] + d[None, :]) / 2.0
    iu = np.triu_indices(d.size)
    return float(np.median(walsh[iu]))


def rank_biserial(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> float:
    """Matched-pairs rank-biserial effect size in ``[-1, 1]``.

    Defined as ``(R+ - R-) / (R+ + R-)`` where ``R+`` and ``R-`` are the
    sums of positive and negative ranks of ``|d_i|`` among non-zero paired
    differences.  Positive values favour ``a`` over ``b``.
    """
    a, b = _align(a, b)
    d = a - b
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1.0
    r_plus = float(ranks[d > 0].sum())
    r_minus = float(ranks[d < 0].sum())
    denom = r_plus + r_minus
    return float((r_plus - r_minus) / denom) if denom else 0.0


def bonferroni_threshold(n_tests: int, alpha: float = 0.05) -> float:
    """Return ``alpha / n_tests`` (Bonferroni family-wise correction)."""
    if n_tests <= 0:
        raise ValueError(f"n_tests must be ≥ 1, got {n_tests}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return float(alpha / n_tests)


# ---------------------------------------------------------------------------
# High-level results
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PairwiseResult:
    """One method-vs-method comparison row."""

    method_a: str
    method_b: str
    n: int
    mean_diff: float
    ci95_low: float
    ci95_high: float
    hodges_lehmann: float
    rank_biserial: float
    wilcoxon_stat: float
    wilcoxon_p: float

    def as_row(self) -> dict[str, float | str | int]:
        return {
            "vs": self.method_b,
            "n": self.n,
            "mean_diff": round(self.mean_diff, 4),
            "ci95_lo": round(self.ci95_low, 4),
            "ci95_hi": round(self.ci95_high, 4),
            "HL": round(self.hodges_lehmann, 4),
            "r_rb": round(self.rank_biserial, 4),
            "p": self.wilcoxon_p,
        }


@dataclass(frozen=True, slots=True)
class FriedmanResult:
    """Friedman omnibus result across ``k`` methods."""

    statistic: float
    p_value: float
    n_seeds: int
    n_methods: int

    def as_row(self) -> dict[str, float | int]:
        return {
            "friedman_stat": round(self.statistic, 4),
            "friedman_p": self.p_value,
            "n_seeds": self.n_seeds,
            "n_methods": self.n_methods,
        }


def friedman_omnibus(data: dict[str, Sequence[float]]) -> FriedmanResult:
    """Friedman χ² test across methods.

    Parameters
    ----------
    data:
        Mapping ``method_name -> per-seed scores``.  All arrays must share the
        same length and seed ordering.
    """
    arrays = [np.asarray(v, dtype=np.float64) for v in data.values()]
    if len(arrays) < 3:
        raise ValueError(f"Friedman test needs ≥ 3 methods, got {len(arrays)}")
    n = arrays[0].size
    if any(x.size != n for x in arrays):
        raise ValueError("all per-method arrays must have the same length")
    if n < 6:
        raise ValueError(f"Friedman test needs ≥ 6 seeds, got {n}")
    stat, p = friedmanchisquare(*arrays)
    return FriedmanResult(
        statistic=float(stat),
        p_value=float(p),
        n_seeds=n,
        n_methods=len(arrays),
    )


def pairwise_report(
    data: dict[str, Sequence[float]],
    *,
    target: str,
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
    confidence_level: float = CONFIDENCE_LEVEL,
    random_state: int = 42,
) -> list[PairwiseResult]:
    """One method vs. every other method in ``data``.

    Parameters
    ----------
    data:
        Mapping ``method_name -> per-seed scores``.  Every non-target method
        is compared against ``target`` using the full protocol (Wilcoxon +
        paired bootstrap + HL + rank-biserial).
    target:
        Name of the focal method (e.g. ``"der_pp_a"``).  Must be a key of
        ``data``.

    Returns
    -------
    List of :class:`PairwiseResult` in the order of ``data`` (minus ``target``).
    """
    if target not in data:
        raise KeyError(f"target {target!r} not in data keys {sorted(data)}")
    target_vals = np.asarray(data[target], dtype=np.float64)
    results: list[PairwiseResult] = []
    for method, vals in data.items():
        if method == target:
            continue
        a = target_vals
        b = np.asarray(vals, dtype=np.float64)
        a, b = _align(a, b)
        if a.size < 6:
            continue
        try:
            stat, p = paired_wilcoxon(a, b)
        except ValueError:
            continue
        mean_diff, lo, hi = paired_bootstrap_ci(
            a, b,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            random_state=random_state,
        )
        results.append(
            PairwiseResult(
                method_a=target,
                method_b=method,
                n=int(a.size),
                mean_diff=mean_diff,
                ci95_low=lo,
                ci95_high=hi,
                hodges_lehmann=hodges_lehmann(a, b),
                rank_biserial=rank_biserial(a, b),
                wilcoxon_stat=stat,
                wilcoxon_p=p,
            )
        )
    return results


# ---------------------------------------------------------------------------
# CLI: `python -m benchmark.stats --input <file.json>`
# ---------------------------------------------------------------------------
def _read_pivot(path: Path, metric: str) -> dict[str, list[float]]:
    """Accept either a JSON file:

        {"method_a": [s1, s2, ...], "method_b": [...], ...}

    or a CSV with columns ``method, seed, <metric>``.
    """
    text = path.read_text()
    if path.suffix == ".json":
        return json.loads(text)
    if path.suffix == ".csv":
        import pandas as pd

        df = pd.read_csv(path)
        if metric not in df.columns:
            raise KeyError(f"metric column {metric!r} not found; "
                           f"available: {list(df.columns)}")
        return {m: g[metric].tolist() for m, g in df.groupby("method")}
    raise ValueError(f"unsupported input suffix: {path.suffix}")


def main(argv: Iterable[str] | None = None) -> int:
    """Command-line entry point for ``python -m benchmark.stats``."""
    parser = argparse.ArgumentParser(
        prog="benchmark.stats",
        description="Run paired Wilcoxon + bootstrap CIs + Friedman across methods.",
    )
    parser.add_argument("--input", type=Path, required=True,
                        help="JSON dict or CSV with per-seed scores.")
    parser.add_argument("--metric", default="stability",
                        help="(CSV only) column to pivot on.  Default: stability.")
    parser.add_argument("--target", default="der_pp_a",
                        help="Focal method for pairwise comparisons.")
    parser.add_argument("--output-json", type=Path, default=None,
                        help="Write structured report to this path.")
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="Family-wise significance level (default 0.05).")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    data = _read_pivot(args.input, args.metric)
    pairwise = pairwise_report(data, target=args.target,
                               random_state=args.random_state)
    friedman = friedman_omnibus(data)
    alpha_bonf = bonferroni_threshold(len(pairwise), alpha=args.alpha)

    report = {
        "target": args.target,
        "alpha_bonferroni": alpha_bonf,
        "friedman": friedman.as_row(),
        "pairwise": [r.as_row() for r in pairwise],
    }
    payload = json.dumps(report, indent=2, default=float)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
