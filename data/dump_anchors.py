"""Dump deterministic held-out anchor sets to JSON, matching the
``AnchorSet.from_held_out`` sampler in ``~/qstack/code/data.py``.

Bypasses the ProvenanceDataset class to avoid heavy node-feature loading;
reads ``edges.parquet`` directly and reproduces the windowing + sampling
logic inline so each JSON record carries only what the Croissant schema
asks for: ``{edge_id, window_idx, label, edge_type, dataset}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Same constants used in qstack/code/data.py
DEFAULT_WINDOW_PERCENTILES: tuple[float, ...] = (0.0, 0.60, 0.75, 0.85, 0.95, 1.0)

DARPA_EDGE_TYPE_NAMES: dict[int, str] = {
    0: "EVENT_OPEN", 1: "EVENT_CLOSE", 2: "EVENT_READ", 3: "EVENT_WRITE",
    4: "EVENT_LSEEK", 5: "EVENT_FCNTL", 6: "EVENT_EXECUTE", 7: "EVENT_FORK",
    8: "EVENT_CLONE", 9: "EVENT_EXIT", 10: "EVENT_KILL", 11: "EVENT_SIGNAL",
    12: "EVENT_MMAP", 13: "EVENT_MPROTECT", 14: "EVENT_CONNECT",
    15: "EVENT_ACCEPT", 16: "EVENT_OTHER",
}

CICIDS_EDGE_TYPE_NAMES: dict[int, str] = {
    0: "TCP_HTTP", 1: "TCP_HTTPS", 2: "TCP_SSH", 3: "TCP_FTP",
    4: "UDP_DNS", 5: "TCP_HIGH", 6: "TCP_LOW", 7: "OTHER",
}


def _load_edges(processed_dir: Path) -> pd.DataFrame:
    pq = processed_dir / "edges.parquet"
    csv = processed_dir / "edges.csv"
    return pd.read_parquet(pq) if pq.exists() else pd.read_csv(csv)


def _compute_window_boundaries(ts: np.ndarray, percentiles=DEFAULT_WINDOW_PERCENTILES) -> list[float]:
    pct_values = [p * 100 for p in percentiles]
    return list(np.percentile(ts, pct_values))


def _window_index_per_edge(ts: np.ndarray, boundaries: list[float]) -> np.ndarray:
    """Assign each edge to a window using the same intervals as get_window_indices."""
    n_windows = len(boundaries) - 1
    out = np.full(len(ts), -1, dtype=np.int64)
    for w in range(n_windows):
        t_low, t_high = boundaries[w], boundaries[w + 1]
        if w == 0:
            mask = (ts >= t_low) & (ts < t_high)
        elif w == n_windows - 1:
            mask = (ts >= t_low) & (ts <= t_high)
        else:
            mask = (ts >= t_low) & (ts < t_high)
        out[mask] = w
    return out


def sample_anchors(processed_dir: Path, dataset_key: str, *, anchor_count: int, seed: int) -> list[dict]:
    df = _load_edges(processed_dir)
    label = df["label"].to_numpy(np.int64)
    etype = df["edge_type"].to_numpy(np.int64)
    ts = df["timestamp"].to_numpy(np.float64)

    boundaries = _compute_window_boundaries(ts)
    window = _window_index_per_edge(ts, boundaries)
    n_windows = len(boundaries) - 1

    # Mirror main.py: anchor_window = first window with attacks; held-out = last window with attacks (excluding anchor_window).
    anchor_window = -1
    for w in range(n_windows):
        if int(((window == w) & (label == 1)).sum()) > 0:
            anchor_window = w
            break
    held_out = anchor_window
    for w in range(n_windows - 1, -1, -1):
        n_atk = int(((window == w) & (label == 1)).sum())
        if n_atk > 0 and w != anchor_window:
            held_out = w
            break

    train_windows = [w for w in range(n_windows) if w != held_out]
    train_mask = np.isin(window, train_windows)
    train_edges = set(int(i) for i in np.where(train_mask)[0])

    eval_indices = np.where(window == held_out)[0]
    held_out_mask = np.array([int(i) not in train_edges for i in eval_indices])
    eval_indices = eval_indices[held_out_mask]

    eval_labels = label[eval_indices]
    attack_idx = eval_indices[eval_labels == 1]
    benign_idx = eval_indices[eval_labels == 0]

    rng = np.random.RandomState(seed)
    n_each = anchor_count // 2

    n_atk = min(n_each, len(attack_idx))
    chosen_atk = rng.choice(attack_idx, size=n_atk, replace=False) if n_atk > 0 else np.empty(0, dtype=np.int64)
    n_ben = min(n_each, len(benign_idx))
    chosen_ben = rng.choice(benign_idx, size=n_ben, replace=False) if n_ben > 0 else np.empty(0, dtype=np.int64)

    name_lut = CICIDS_EDGE_TYPE_NAMES if dataset_key == "cicids" else DARPA_EDGE_TYPE_NAMES

    records: list[dict] = []
    for edge_idx in chosen_atk.tolist() + chosen_ben.tolist():
        records.append({
            "edge_id": int(edge_idx),
            "window_idx": int(window[edge_idx]),
            "label": int(label[edge_idx]),
            "edge_type": name_lut.get(int(etype[edge_idx]), f"TYPE_{int(etype[edge_idx])}"),
            "dataset": dataset_key,
        })
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root", type=Path, default=Path("./data/processed"),
        help=(
            "Directory containing one subdirectory per dataset "
            "(trace/, theia/, cicids/), each with edges.parquet or edges.csv. "
            "Obtain DARPA-TC raw data via the ProvCTDG pipeline and CICIDS2017 "
            "via UNB CIC, then preprocess locally."
        ),
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("./data/anchors"),
        help="Where to write anchors-{trace,theia,cicids}.json (default: ./data/anchors).",
    )
    parser.add_argument("--anchor-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict] = []
    for ds in ("trace", "theia", "cicids"):
        ds_dir = args.data_root / ds
        if not ds_dir.exists():
            print(f"  [skip] {ds_dir} missing", file=sys.stderr)
            continue
        records = sample_anchors(ds_dir, ds, anchor_count=args.anchor_count, seed=args.seed)
        out_path = args.out_dir / f"anchors-{ds}.json"
        out_path.write_text(json.dumps(records, indent=2) + "\n")
        n_atk = sum(r["label"] == 1 for r in records)
        n_ben = sum(r["label"] == 0 for r in records)
        held_out_w = records[0]["window_idx"] if records else -1
        summary.append({
            "dataset": ds, "n_anchors": len(records),
            "n_attack": n_atk, "n_benign": n_ben,
            "held_out_window": held_out_w, "out_path": str(out_path),
        })
        print(f"  [{ds:<7}] {len(records):4d} anchors ({n_atk} attack + {n_ben} benign), W{held_out_w} -> {out_path}")
    (args.out_dir / "_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
