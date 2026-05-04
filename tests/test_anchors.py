"""Smoke tests for :mod:`benchmark.anchors`.

Scope: API contract + numeric ground truth on tiny hand-built inputs.
Not a substitute for the full paper-level numerical audit, which uses
the archived anchor JSONs on HuggingFace (see README).
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from benchmark.anchors import (
    EXPECTED_SIZES,
    Anchor,
    AnchorSet,
    cosine_stability,
    load_anchors,
    mean_stability,
    save_anchors,
)


# ---------------------------------------------------------------------------
# Anchor schema
# ---------------------------------------------------------------------------
class TestAnchor:
    def test_valid_anchor_constructs(self) -> None:
        a = Anchor(edge_id=7, window_idx=2, label=1, edge_type="read")
        assert a.edge_id == 7 and a.label == 1

    @pytest.mark.parametrize("bad_idx", [0, -1, 6, 99])
    def test_window_idx_out_of_range_rejected(self, bad_idx: int) -> None:
        with pytest.raises(ValueError, match="window_idx"):
            Anchor(edge_id=0, window_idx=bad_idx, label=0, edge_type="x")

    @pytest.mark.parametrize("bad_label", [-1, 2, 99])
    def test_label_binary_enforced(self, bad_label: int) -> None:
        with pytest.raises(ValueError, match="label"):
            Anchor(edge_id=0, window_idx=1, label=bad_label, edge_type="x")

    def test_negative_edge_id_rejected(self) -> None:
        with pytest.raises(ValueError, match="edge_id"):
            Anchor(edge_id=-1, window_idx=1, label=0, edge_type="x")


# ---------------------------------------------------------------------------
# AnchorSet
# ---------------------------------------------------------------------------
class TestAnchorSet:
    def test_unknown_dataset_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown dataset"):
            AnchorSet("nope", [])

    def test_len_and_iter(self) -> None:
        anchors = [Anchor(i, 1, 0, "e") for i in range(3)]
        s = AnchorSet("trace", anchors)
        assert len(s) == 3
        assert [a.edge_id for a in s] == [0, 1, 2]

    def test_validate_strict_raises_on_size_mismatch(self) -> None:
        s = AnchorSet("trace", [Anchor(0, 1, 0, "e")])
        with pytest.raises(ValueError, match="paper expects"):
            s.validate(strict=True)

    def test_validate_non_strict_warns(self) -> None:
        s = AnchorSet("trace", [Anchor(0, 1, 0, "e")])
        with pytest.warns(RuntimeWarning, match="paper expects"):
            s.validate(strict=False)

    def test_validate_rejects_duplicate_edge_ids(self) -> None:
        dup = [Anchor(7, 1, 0, "e"), Anchor(7, 2, 1, "e")]
        s = AnchorSet("trace", dup)
        with pytest.raises(ValueError, match="not unique"):
            s.validate(strict=False)

    def test_json_roundtrip(self) -> None:
        s = AnchorSet("trace", [Anchor(0, 2, 1, "read"), Anchor(1, 3, 0, "exec")])
        roundtrip = AnchorSet.from_json("trace", s.to_json())
        assert list(roundtrip) == list(s)
        # JSON payload is valid JSON
        assert isinstance(json.loads(s.to_json()), list)


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------
class TestAnchorIO:
    def test_save_load_roundtrip(self, tmp_path) -> None:
        s = AnchorSet("theia", [Anchor(0, 1, 0, "e"), Anchor(1, 1, 1, "e")])
        path = save_anchors(s, tmp_path / "anchors-theia.json")
        loaded = load_anchors(path)
        assert loaded.dataset == "theia"
        assert list(loaded) == list(s)

    def test_load_infers_dataset_from_filename(self, tmp_path) -> None:
        s = AnchorSet("cicids", [Anchor(0, 1, 0, "tcp_in")])
        path = save_anchors(s, tmp_path / "anchors-cicids.json")
        loaded = load_anchors(path)
        assert loaded.dataset == "cicids"

    def test_load_rejects_misnamed_file_without_explicit_dataset(self, tmp_path) -> None:
        path = tmp_path / "random-name.json"
        path.write_text("[]")
        with pytest.raises(ValueError, match="Cannot infer dataset"):
            load_anchors(path)


# ---------------------------------------------------------------------------
# Stability metric numerics
# ---------------------------------------------------------------------------
class TestCosineStability:
    def test_identical_vectors_give_one(self) -> None:
        v = np.array([1.0, 2.0, 3.0])
        assert cosine_stability(v, v) == pytest.approx(1.0)

    def test_antiparallel_vectors_give_minus_one(self) -> None:
        v = np.array([1.0, 0.0, 0.0])
        assert cosine_stability(v, -v) == pytest.approx(-1.0)

    def test_orthogonal_vectors_give_zero(self) -> None:
        assert cosine_stability([1, 0, 0], [0, 1, 0]) == pytest.approx(0.0)

    def test_zero_vector_returns_zero_no_nan(self) -> None:
        out = cosine_stability([1.0, 2.0], [0.0, 0.0])
        assert out == 0.0
        assert not math.isnan(out)

    def test_mismatched_length_is_zero_padded(self) -> None:
        # Same direction but different length -> cosine should still be 1
        assert cosine_stability([1.0, 0.0, 0.0], [1.0]) == pytest.approx(1.0)


class TestMeanStability:
    def test_empty_common_anchors_returns_zero(self) -> None:
        out = mean_stability([(0, np.array([1.0]))], [(1, np.array([1.0]))])
        assert out["n_common"] == 0
        assert out["mean_stability"] == 0.0

    def test_common_anchors_averaged(self) -> None:
        a_t = [(0, np.array([1.0, 0.0])), (1, np.array([1.0, 0.0]))]
        a_t1 = [(0, np.array([1.0, 0.0])), (1, np.array([0.0, 1.0]))]
        out = mean_stability(a_t, a_t1)
        assert out["n_common"] == 2
        # One anchor gives 1.0, the other gives 0.0 → mean 0.5
        assert out["mean_stability"] == pytest.approx(0.5)
        assert set(out["per_anchor"]) == {0, 1}


# ---------------------------------------------------------------------------
# Paper-pinned constants
# ---------------------------------------------------------------------------
def test_expected_sizes_match_paper() -> None:
    assert EXPECTED_SIZES == {"trace": 412, "theia": 424, "cicids": 500}
