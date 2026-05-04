"""Smoke tests for :mod:`benchmark.degeneracy`.

Checks M-mass arithmetic, the M* threshold rule, and the batch verdict
helper.  Intentionally small: the rule is a one-line inequality and
what matters is that it stays exactly as pre-specified in the paper.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmark.degeneracy import (
    MASS_THRESHOLD_FACTOR,
    DegeneracyVerdict,
    attribution_mass,
    degeneracy_threshold,
    is_degenerate,
    verdict,
)


# ---------------------------------------------------------------------------
# Pre-specified constants — changing these invalidates the paper.
# ---------------------------------------------------------------------------
def test_mass_threshold_factor_is_pre_specified() -> None:
    assert MASS_THRESHOLD_FACTOR == 0.5


# ---------------------------------------------------------------------------
# attribution_mass
# ---------------------------------------------------------------------------
class TestAttributionMass:
    def test_empty_is_zero(self) -> None:
        assert attribution_mass([]) == 0.0

    def test_single_unit_vector(self) -> None:
        assert attribution_mass([np.array([1.0, 0.0])]) == pytest.approx(1.0)

    def test_mean_of_norms(self) -> None:
        vecs = [np.array([3.0, 4.0]), np.array([0.0, 0.0]), np.array([1.0])]
        # Norms: 5, 0, 1 -> mean 2.0
        assert attribution_mass(vecs) == pytest.approx(2.0)

    def test_empty_vector_is_skipped_not_counted_as_zero(self) -> None:
        # Empty arrays are skipped entirely (they don't contribute a 0 term).
        vecs = [np.array([]), np.array([3.0, 4.0])]
        assert attribution_mass(vecs) == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# degeneracy_threshold / is_degenerate
# ---------------------------------------------------------------------------
class TestDegeneracyThreshold:
    def test_default_factor(self) -> None:
        assert degeneracy_threshold(1.0) == pytest.approx(0.5)
        assert degeneracy_threshold(0.4) == pytest.approx(0.2)

    def test_custom_factor(self) -> None:
        assert degeneracy_threshold(1.0, factor=0.25) == pytest.approx(0.25)

    def test_negative_static_mass_rejected(self) -> None:
        with pytest.raises(ValueError, match="m_static"):
            degeneracy_threshold(-1.0)

    def test_non_positive_factor_rejected(self) -> None:
        with pytest.raises(ValueError, match="factor"):
            degeneracy_threshold(1.0, factor=0.0)


class TestIsDegenerate:
    def test_strictly_below_threshold(self) -> None:
        assert is_degenerate(0.1, 0.5) is True

    def test_at_threshold_is_not_degenerate(self) -> None:
        # Paper uses strict '<': a method sitting exactly at M* is still OK.
        assert is_degenerate(0.5, 0.5) is False

    def test_above_threshold(self) -> None:
        assert is_degenerate(0.6, 0.5) is False


# ---------------------------------------------------------------------------
# Batch verdict
# ---------------------------------------------------------------------------
class TestVerdict:
    def test_mapping_input(self) -> None:
        methods = {"naive": 0.1, "der_pp_a": 0.8, "static": 1.0}
        out = verdict(methods, m_static=1.0)
        assert len(out) == 3
        names = [v.method for v in out]
        assert set(names) == {"naive", "der_pp_a", "static"}

    def test_flag_below_half_static(self) -> None:
        out = verdict({"low": 0.4, "high": 0.6}, m_static=1.0)
        by_name = {v.method: v for v in out}
        assert by_name["low"].degenerate is True
        assert by_name["high"].degenerate is False
        assert by_name["low"].m_star == pytest.approx(0.5)

    def test_sequence_input_preserves_order(self) -> None:
        pairs = [("c", 0.3), ("a", 0.7), ("b", 0.1)]
        out = verdict(pairs, m_static=1.0)
        assert [v.method for v in out] == ["c", "a", "b"]

    def test_verdict_row_schema(self) -> None:
        v = DegeneracyVerdict(method="m", m_method=0.123456789,
                              m_star=0.5, degenerate=True)
        row = v.as_row()
        assert row == {"method": "m", "M": 0.123457, "M_star": 0.5, "degenerate": True}
