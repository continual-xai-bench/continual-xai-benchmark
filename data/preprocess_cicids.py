"""Preprocess CICIDS2017 flow CSVs into a TGN-ready temporal graph.

Maps the UNB CIC "MachineLearningCVE" flow dumps to a single edge table
with a deterministic 5-window temporal split:

===== =================== ================================
W     Day                 Attack content
===== =================== ================================
W0    Monday              Benign only (warm-up)
W1    Tuesday             FTP-Patator, SSH-Patator
W2    Wednesday           DoS, Heartbleed
W3    Thursday            Web attacks + Infiltration
W4    Friday              Bot, PortScan, DDoS
===== =================== ================================

The output matches the ``ProvenanceDataset`` schema used by the TGN
training loop (see paper App. A)::

    edges.parquet  # src, dst, edge_type, timestamp, feat_0..feat_7, label
    metadata.json  # node/edge counts, schema, feature dim
    node_map.json  # IP-address -> integer node id

Usage
-----
::

    python -m data.preprocess_cicids \\
        --input-dir  ~/data/CICIDS2017/MachineLearningCVE \\
        --output-dir ~/data/processed/cicids

The raw CSVs must be obtained directly from UNB CIC under their
research license (see https://www.unb.ca/cic/datasets/ids-2017.html);
we do not redistribute them.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["DAY_FILES", "SELECTED_FEATURES", "main", "preprocess"]

log = logging.getLogger(__name__)


#: Day-by-day mapping from CSV filename → window index.  The ordering
#: is the paper-pinned 5-window schedule.
DAY_FILES: tuple[tuple[str, int], ...] = (
    ("Monday-WorkingHours.pcap_ISCX.csv", 0),
    ("Tuesday-WorkingHours.pcap_ISCX.csv", 1),
    ("Wednesday-workingHours.pcap_ISCX.csv", 2),
    ("Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv", 3),
    ("Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv", 3),
    ("Friday-WorkingHours-Morning.pcap_ISCX.csv", 4),
    ("Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", 4),
    ("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", 4),
)

#: Eight flow features kept as edge features.  Chosen for high variance
#: across attack / benign classes in the CIC authors' feature-importance
#: analysis (see the CICIDS2017 paper, Table V).
SELECTED_FEATURES: tuple[str, ...] = (
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Packet Length Mean",
)

# Port-range -> edge type id.  Paper-pinned ordering; changing these
# invalidates any cached `metadata.json` schema.
_PORT_EDGE_TYPES: tuple[tuple[Iterable[int] | range, int], ...] = (
    ((80, 8080, 8000), 0),  # HTTP
    ((443,), 1),             # HTTPS
    ((22,), 2),              # SSH
    ((20, 21), 3),           # FTP
    ((53,), 4),              # DNS
)
_EDGE_TYPE_HIGH_PORT = 5      # ephemeral > 1024
_EDGE_TYPE_LOW_PORT = 6       # 1..1024 but not in the specials above
_EDGE_TYPE_OTHER = 7          # port 0 or unparseable


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_flow_csv(path: Path) -> pd.DataFrame:
    """Load a CICIDS CSV, tolerating its known encoding / inf quirks."""
    try:
        df = pd.read_csv(path, encoding="utf-8", low_memory=False,
                         on_bad_lines="skip")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1", low_memory=False,
                         on_bad_lines="skip")
    df.columns = df.columns.str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    return df


def _edge_type_from_port(port: int) -> int:
    for ports, etype in _PORT_EDGE_TYPES:
        if port in ports:
            return etype
    if port > 1024:
        return _EDGE_TYPE_HIGH_PORT
    if 0 < port <= 1024:
        return _EDGE_TYPE_LOW_PORT
    return _EDGE_TYPE_OTHER


def _extract_ips(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return (src_ip, dst_ip) series, parsing Flow ID as fallback."""
    if "Source IP" in df.columns:
        return (
            df["Source IP"].astype(str).str.strip(),
            df["Destination IP"].astype(str).str.strip(),
        )
    if "Flow ID" in df.columns:
        parts = df["Flow ID"].astype(str).str.split("-", n=2, expand=True)
        if parts.shape[1] >= 2:
            return parts[0].str.strip(), parts[1].str.strip()
    raise KeyError(
        "Neither 'Source IP' / 'Destination IP' nor 'Flow ID' present; "
        f"available columns: {list(df.columns[:10])}..."
    )


def _select_features(df: pd.DataFrame) -> np.ndarray:
    """Return an ``(n, 8)`` float64 matrix of the 8 paper-selected features."""
    cols: list[pd.Series] = []
    for name in SELECTED_FEATURES:
        if name in df.columns:
            cols.append(pd.to_numeric(df[name], errors="coerce").fillna(0.0))
        else:
            # Case-insensitive fuzzy match on column names (CICIDS has
            # inconsistent capitalisation across day files).
            lower = name.lower()
            match = next(
                (c for c in df.columns if lower in c.lower()),
                None,
            )
            if match is None:
                log.warning("feature %r missing; filling zeros", name)
                cols.append(pd.Series(np.zeros(len(df)), dtype=np.float64))
            else:
                cols.append(pd.to_numeric(df[match], errors="coerce").fillna(0.0))
    feats = np.column_stack([c.to_numpy() for c in cols]).astype(np.float64)

    # Winsorise per-column to the inner 1-99 percentile range to tame
    # CICIDS's extreme outliers, then leave global z-score normalisation
    # to the caller of :func:`preprocess`.
    for j in range(feats.shape[1]):
        lo, hi = np.percentile(feats[:, j], (1, 99))
        feats[:, j] = np.clip(feats[:, j], lo, hi)
    return feats


def _build_day_frame(
    df: pd.DataFrame,
    *,
    window_idx: int,
    node_map: dict[str, int],
    timestamp_offset: int,
) -> tuple[pd.DataFrame, int]:
    """Return a per-day edge frame and the next timestamp offset."""
    src_ips, dst_ips = _extract_ips(df)
    src_ids = src_ips.map(lambda ip: node_map.setdefault(ip, len(node_map)))
    dst_ids = dst_ips.map(lambda ip: node_map.setdefault(ip, len(node_map)))

    ports = pd.to_numeric(df.get("Destination Port", 0), errors="coerce").fillna(0)
    edge_types = ports.astype(int).map(_edge_type_from_port)

    feats = _select_features(df)

    # Binary labels: everything except "BENIGN" is an attack.
    label_col = df.columns[-1]
    labels = (df[label_col].astype(str).str.strip() != "BENIGN").astype(int)

    n = len(df)
    timestamps = np.arange(n, dtype=np.float64) + timestamp_offset

    out = pd.DataFrame({
        "src": src_ids.astype(np.int64).to_numpy(),
        "dst": dst_ids.astype(np.int64).to_numpy(),
        "edge_type": edge_types.astype(np.int64).to_numpy(),
        "timestamp": timestamps,
        "window": np.full(n, window_idx, dtype=np.int64),
        "label": labels.astype(np.int64).to_numpy(),
    })
    for j in range(feats.shape[1]):
        out[f"feat_{j}"] = feats[:, j]

    # Return offset advanced by n + a fixed gap between days.
    return out, timestamp_offset + n + 1_000


def _normalise_features(df: pd.DataFrame) -> pd.DataFrame:
    """Global z-score normalisation across the feature columns."""
    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    for col in feat_cols:
        mu = float(df[col].mean())
        sd = float(df[col].std())
        df[col] = (df[col] - mu) / sd if sd > 0 else 0.0
    return df


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------
def preprocess(input_dir: Path, output_dir: Path) -> dict[str, object]:
    """Run the full preprocessing pipeline.

    Parameters
    ----------
    input_dir:
        Path containing the eight CICIDS ``*.pcap_ISCX.csv`` files.
    output_dir:
        Where to write ``edges.parquet``, ``metadata.json``, and
        ``node_map.json``.  Created if missing.

    Returns
    -------
    The metadata dict (also serialised to ``metadata.json``).
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    node_map: dict[str, int] = {}
    frames: list[pd.DataFrame] = []
    timestamp_offset = 0

    for filename, window_idx in DAY_FILES:
        path = input_dir / filename
        if not path.exists():
            log.warning("missing %s — skipping (window %d incomplete)",
                        filename, window_idx)
            continue

        log.info("loading %s (window %d)", filename, window_idx)
        df = _read_flow_csv(path)
        frame, timestamp_offset = _build_day_frame(
            df,
            window_idx=window_idx,
            node_map=node_map,
            timestamp_offset=timestamp_offset,
        )
        frames.append(frame)
        log.info("  %d edges, %d attacks, %d unique nodes so far",
                 len(frame), int(frame["label"].sum()), len(node_map))

    if not frames:
        raise FileNotFoundError(
            f"No CICIDS CSVs found in {input_dir}; expected one of "
            f"{[n for n, _ in DAY_FILES]}"
        )

    log.info("concatenating %d day frames", len(frames))
    full = pd.concat(frames, ignore_index=True)
    full = _normalise_features(full)
    full.sort_values("timestamp", inplace=True)
    full.reset_index(drop=True, inplace=True)

    # Write edges (parquet preferred; fall back to CSV if pyarrow is absent).
    try:
        full.to_parquet(output_dir / "edges.parquet", index=False)
        edges_path = output_dir / "edges.parquet"
    except ImportError:
        edges_path = output_dir / "edges.csv"
        full.to_csv(edges_path, index=False)
        log.warning("pyarrow unavailable; wrote CSV instead of Parquet")

    feat_cols = [c for c in full.columns if c.startswith("feat_")]
    metadata: dict[str, object] = {
        "dataset": "CICIDS2017",
        "schema_version": 1,
        "num_nodes": len(node_map),
        "num_edges": len(full),
        "num_edge_types": int(full["edge_type"].nunique()),
        "num_node_types": 1,
        "edge_feature_dim": len(feat_cols),
        "num_attack": int(full["label"].sum()),
        "num_benign": int((full["label"] == 0).sum()),
        "windows": {
            "W0": "Monday (benign warm-up)",
            "W1": "Tuesday (FTP/SSH Patator)",
            "W2": "Wednesday (DoS + Heartbleed)",
            "W3": "Thursday (Web attacks + Infiltration)",
            "W4": "Friday (Bot + PortScan + DDoS)",
        },
        "edges_file": edges_path.name,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (output_dir / "node_map.json").write_text(json.dumps(node_map))

    log.info("wrote %s (%d edges, %d nodes)", edges_path, len(full), len(node_map))
    return metadata


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="data.preprocess_cicids",
        description=(
            "Preprocess CICIDS2017 into a TGN-ready temporal graph "
            "with the paper's 5-window schedule."
        ),
    )
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Path to UNB CIC 'MachineLearningCVE' directory.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Where to write edges.parquet and metadata.json.")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable INFO-level logging.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    meta = preprocess(args.input_dir, args.output_dir)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
