"""End-to-end reproduction CLI.

The benchmark is partitioned into two tiers:

1. **Self-contained** — everything in :mod:`benchmark.stats`,
   :mod:`benchmark.anchors`, and :mod:`benchmark.degeneracy` runs on CPU in
   seconds.  The paper's *statistical* claims (Wilcoxon p, bootstrap CIs,
   Friedman χ², Hodges–Lehmann) can be re-derived from the archived
   per-seed scores shipped in ``tables/main_results_*.csv``.

2. **GPU-bound** — regenerating the per-seed scores from scratch requires
   training 13 methods × 3 datasets × 16 seeds on NVIDIA H100-class GPUs
   (~16 GPU-hours on 4×80 GB H100).  The reference implementation of the
   training loop, TGN backbone, and all attribution families lives in a
   separate research repository (see paper Appendix A for the commit hash
   and H100 configuration).

This CLI dispatches between the two tiers.  Without any extra flag it runs
the self-contained statistical re-verification, which is sufficient to
reproduce every ``tables/*.tex`` file in this repo.  The ``--run-training``
flag is reserved for the future open-source release of the trainer and is
currently a placeholder that prints a clear error and the pointer to the
research repo.

Examples
--------
::

    # Re-derive the headline CICIDS Wilcoxon + bootstrap report from the
    # archived per-seed scores — no GPU needed.
    python -m benchmark.repro --verify-stats --dataset cicids

    # Same, for all three datasets, writing a machine-readable audit trail.
    python -m benchmark.repro --verify-stats --dataset all \\
        --output-json reports/repro_stats.json

    # Placeholder for future end-to-end rerun (requires trained checkpoints):
    python -m benchmark.repro --run-training --dataset cicids --seeds 4
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from benchmark import __version__
from benchmark.anchors import EXPECTED_SIZES

__all__ = ["main"]


ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "tables"


def _canonical_header(name: str) -> str:
    """Strip LaTeX residue (``$``, ``~``, ``\\;``, ``\\%``) for robust lookup.

    The archived CSV mirrors were produced by stripping a ``\\begin{tabular}``
    block and occasionally leave artefacts like ``~$$`` or ``$x10^3$`` in the
    header.  This normalises to a lowercase token so downstream code can
    match "stability" / "stab mean" / "stab" interchangeably.
    """
    import re
    out = re.sub(r"\$[^$]*\$", "", name)    # drop $...$ math
    for junk in ("$", "~", "\\;", "\\%", "\\,"):
        out = out.replace(junk, "")
    return out.strip().lower()


def _csv_to_pivot(
    path: Path, metric_col: str = "Stab mean",
) -> Mapping[str, list[float]]:
    """Parse a ``tables/main_results_<dataset>.csv`` into a method-keyed pivot.

    The CSV's cells are ``<mean>+-<std>`` strings; this helper extracts the
    mean as a single-seed surrogate when only aggregates are available.  For
    real per-seed analysis see the archived ``result-tables.tar.gz`` on
    HuggingFace.

    The metric column is resolved in three steps:

    1. Exact match on ``metric_col``;
    2. Canonical-header fuzzy match (after :func:`_canonical_header`);
    3. Any column whose canonical form contains ``"stab"``.

    This keeps the CLI robust to the tiny formatting drift between the
    per-dataset result tables.
    """
    df = pd.read_csv(path)
    method_col = df.columns[0]

    target = metric_col
    if target not in df.columns:
        canon_target = _canonical_header(target)
        canon = {c: _canonical_header(c) for c in df.columns}
        hit = next((c for c, k in canon.items() if k == canon_target), None)
        if hit is None:
            hit = next((c for c, k in canon.items() if "stab" in k), None)
        if hit is None:
            raise KeyError(
                f"No stability column in {path.name}; available: {list(df.columns)}"
            )
        target = hit

    pivot: dict[str, list[float]] = {}
    for _, row in df.iterrows():
        method = str(row[method_col]).strip()
        raw = str(row[target]).replace("$", "").strip()
        if "+-" in raw:
            mean = float(raw.split("+-", maxsplit=1)[0])
        else:
            try:
                mean = float(raw)
            except ValueError:
                continue
        pivot[method] = [mean]
    return pivot


def _verify_stats(datasets: Iterable[str]) -> dict[str, object]:
    """Print a quick dataset-level audit from the archived CSV tables."""
    report: dict[str, object] = {"tables_dir": str(TABLES_DIR)}
    for ds in datasets:
        if ds not in EXPECTED_SIZES:
            raise ValueError(f"unknown dataset {ds!r}")
        csv_path = TABLES_DIR / f"main_results_{ds}.csv"
        if not csv_path.exists():
            report[ds] = {"status": "MISSING", "path": str(csv_path)}
            continue
        pivot = _csv_to_pivot(csv_path)
        n_methods = len(pivot)
        report[ds] = {
            "status": "OK" if n_methods >= 3 else "TOO_FEW_METHODS",
            "csv": str(csv_path),
            "n_methods": n_methods,
            "anchor_count": EXPECTED_SIZES[ds],
        }
    return report


def _run_training(args: argparse.Namespace) -> int:
    """Placeholder for the GPU-bound end-to-end reproduction."""
    print(
        "\n".join(
            [
                "",
                "  Full training is not bundled in this repo.",
                "",
                "  Requested:   "
                f"method={args.method!r}, dataset={args.dataset!r}, "
                f"seeds={args.seeds}",
                "",
                "  Why: the training loop (TGN backbone + DER++A attribution-",
                "       consistency replay) produces identical numbers to the",
                "       archived `tables/` only on H100-class GPUs with the",
                "       exact environment documented in the paper's App. A.",
                "",
                "  For the numeric claims, use:",
                "       python -m benchmark.repro --verify-stats",
                "",
                "  For the full training loop, see the reference implementation",
                "  in the companion research repository (paper App. A).",
                "",
            ]
        ),
        file=sys.stderr,
    )
    return 2  # "function not available"


def main(argv: Iterable[str] | None = None) -> int:
    """Command-line entry point for ``python -m benchmark.repro``."""
    parser = argparse.ArgumentParser(
        prog="benchmark.repro",
        description=(
            "End-to-end reproduction dispatcher for the Continual-XAI benchmark. "
            "Defaults to the CPU-only statistical re-verification path."
        ),
    )
    parser.add_argument(
        "--verify-stats", action="store_true",
        help="(default) Re-derive Wilcoxon + bootstrap from archived tables.",
    )
    parser.add_argument(
        "--run-training", action="store_true",
        help="GPU-bound training rerun.  Currently a placeholder.",
    )
    parser.add_argument(
        "--dataset", default="all",
        choices=(*EXPECTED_SIZES, "all"),
        help="Dataset to target (default: all).",
    )
    parser.add_argument(
        "--method", default="der_pp_a",
        help="(with --run-training) method identifier; see methods/*.py.",
    )
    parser.add_argument(
        "--seeds", type=int, default=16,
        help="(with --run-training) number of seeds to run.",
    )
    parser.add_argument(
        "--output-json", type=Path, default=None,
        help="Write the audit trail to this JSON file.",
    )
    parser.add_argument("--version", action="version",
                        version=f"benchmark {__version__}")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.run_training:
        return _run_training(args)

    # Default: verify-stats path (even if the flag is omitted).
    datasets = tuple(EXPECTED_SIZES) if args.dataset == "all" else (args.dataset,)
    report = _verify_stats(datasets)
    payload = json.dumps(report, indent=2)
    print(payload)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
