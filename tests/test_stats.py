"""Smoke tests for :mod:`benchmark.stats`.

Verifies the statistical primitives against hand-computable cases and
checks that the pairwise / Friedman wrappers hold their contracts.
Does not reproduce the paper headline numbers — that test belongs to
the full reproduction CLI (``benchmark.repro --verify-stats``).
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmark.stats import (
    BOOTSTRAP_RESAMPLES,
    CONFIDENCE_LEVEL,
    FriedmanResult,
    PairwiseResult,
    bonferroni_threshold,
    friedman_omnibus,
    hodges_lehmann,
    paired_bootstrap_ci,
    paired_wilcoxon,
    pairwise_report,
    rank_biserial,
)


# ---------------------------------------------------------------------------
# Paper-pinned defaults
# ---------------------------------------------------------------------------
def test_paper_defaults_are_locked() -> None:
    assert BOOTSTRAP_RESAMPLES == 10_000
    assert CONFIDENCE_LEVEL == 0.95


# ---------------------------------------------------------------------------
# Bonferroni
# ---------------------------------------------------------------------------
class TestBonferroni:
    def test_single_test_is_alpha(self) -> None:
        assert bonferroni_threshold(1, 0.05) == pytest.approx(0.05)

    def test_n_tests(self) -> None:
        assert bonferroni_threshold(10, 0.05) == pytest.approx(0.005)

    def test_invalid_n(self) -> None:
        with pytest.raises(ValueError):
            bonferroni_threshold(0)

    def test_invalid_alpha(self) -> None:
        with pytest.raises(ValueError):
            bonferroni_threshold(5, alpha=1.0)


# ---------------------------------------------------------------------------
# Paired primitives
# ---------------------------------------------------------------------------
class TestPairedWilcoxon:
    def test_nonzero_diffs_below_six_rejected(self) -> None:
        # 5 non-zero paired diffs -> should refuse (scipy's minimum).
        with pytest.raises(ValueError, match="non-zero"):
            paired_wilcoxon([1, 2, 3, 4, 5], [0, 1, 2, 3, 4])

    def test_strong_shift_gives_small_p(self) -> None:
        rng = np.random.default_rng(0)
        n = 30
        a = rng.normal(loc=1.0, size=n)
        b = rng.normal(loc=0.0, size=n)
        _, p = paired_wilcoxon(a, b)
        assert 0.0 <= p <= 1.0
        assert p < 0.05  # large shift should be detected

    def test_nan_pairs_are_dropped(self) -> None:
        a = [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0]
        b = [0.5, 1.5, 10.0, 3.5, 4.5, 5.5, 6.5]
        _stat, p = paired_wilcoxon(a, b)
        assert 0.0 <= p <= 1.0

    def test_length_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            paired_wilcoxon([1, 2, 3], [1, 2, 3, 4])


class TestPairedBootstrapCi:
    def test_ci_contains_mean_diff(self) -> None:
        rng = np.random.default_rng(42)
        a = rng.normal(loc=1.0, size=50)
        b = rng.normal(loc=0.0, size=50)
        mean, lo, hi = paired_bootstrap_ci(a, b, n_bootstrap=1_000)
        assert lo <= mean <= hi

    def test_degenerate_tiny_sample_rejected(self) -> None:
        with pytest.raises(ValueError, match="≥ 3"):
            paired_bootstrap_ci([1.0], [0.5], n_bootstrap=100)

    def test_deterministic_under_random_state(self) -> None:
        a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        b = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        r1 = paired_bootstrap_ci(a, b, n_bootstrap=500, random_state=7)
        r2 = paired_bootstrap_ci(a, b, n_bootstrap=500, random_state=7)
        assert r1 == r2


class TestHodgesLehmann:
    def test_zero_shift(self) -> None:
        a = [1.0, 2.0, 3.0]
        assert hodges_lehmann(a, a) == pytest.approx(0.0)

    def test_pure_offset(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = a - 2.0
        assert hodges_lehmann(a, b) == pytest.approx(2.0)

    def test_empty_returns_nan(self) -> None:
        assert np.isnan(hodges_lehmann([], []))


class TestRankBiserial:
    def test_a_dominates_b_is_plus_one(self) -> None:
        a = [2.0, 3.0, 4.0, 5.0, 6.0]
        b = [1.0, 2.0, 3.0, 4.0, 5.0]
        # All diffs = +1, so R- = 0 -> rank-biserial = 1
        assert rank_biserial(a, b) == pytest.approx(1.0)

    def test_b_dominates_a_is_minus_one(self) -> None:
        a = [1.0, 2.0, 3.0, 4.0, 5.0]
        b = [2.0, 3.0, 4.0, 5.0, 6.0]
        assert rank_biserial(a, b) == pytest.approx(-1.0)

    def test_all_ties_is_zero(self) -> None:
        a = [1.0, 2.0, 3.0]
        assert rank_biserial(a, a) == 0.0

    def test_bounded(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(10):
            a = rng.normal(size=30)
            b = rng.normal(size=30)
            r = rank_biserial(a, b)
            assert -1.0 <= r <= 1.0


# ---------------------------------------------------------------------------
# High-level wrappers
# ---------------------------------------------------------------------------
class TestFriedmanOmnibus:
    def test_too_few_methods(self) -> None:
        data = {"a": [1, 2, 3, 4, 5, 6], "b": [2, 3, 4, 5, 6, 7]}
        with pytest.raises(ValueError, match="≥ 3 methods"):
            friedman_omnibus(data)

    def test_too_few_seeds(self) -> None:
        data = {"a": [1, 2, 3], "b": [2, 3, 4], "c": [3, 4, 5]}
        with pytest.raises(ValueError, match="≥ 6 seeds"):
            friedman_omnibus(data)

    def test_happy_path(self) -> None:
        rng = np.random.default_rng(0)
        n = 16
        data = {
            "a": rng.normal(loc=0.9, size=n),
            "b": rng.normal(loc=0.5, size=n),
            "c": rng.normal(loc=0.1, size=n),
        }
        result = friedman_omnibus(data)
        assert isinstance(result, FriedmanResult)
        assert result.n_methods == 3 and result.n_seeds == n
        assert 0.0 <= result.p_value <= 1.0


class TestPairwiseReport:
    def test_missing_target(self) -> None:
        with pytest.raises(KeyError, match="target"):
            pairwise_report({"a": [1] * 10, "b": [2] * 10}, target="missing")

    def test_shape(self) -> None:
        rng = np.random.default_rng(0)
        n = 16
        data = {
            "der_pp_a": rng.normal(loc=0.9, size=n),
            "der_pp": rng.normal(loc=0.5, size=n),
            "naive": rng.normal(loc=0.1, size=n),
        }
        results = pairwise_report(data, target="der_pp_a", n_bootstrap=500)
        # Two non-target methods -> two rows.
        assert len(results) == 2
        assert all(isinstance(r, PairwiseResult) for r in results)
        for r in results:
            assert r.method_a == "der_pp_a"
            assert r.n == n
            assert r.ci95_low <= r.mean_diff <= r.ci95_high
            assert 0.0 <= r.wilcoxon_p <= 1.0

    def test_pairwise_row_schema(self) -> None:
        rng = np.random.default_rng(0)
        n = 16
        data = {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
        }
        rows = [r.as_row() for r in pairwise_report(data, target="a", n_bootstrap=200)]
        expected_keys = {"vs", "n", "mean_diff", "ci95_lo", "ci95_hi",
                         "HL", "r_rb", "p"}
        for row in rows:
            assert set(row) == expected_keys
