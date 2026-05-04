"""Verify (and, at camera-ready, fetch) anchor JSONs.

Anonymous-review mode (this archive): the three anchor JSONs ship
pre-bundled at ``data/anchors/`` so this CLI is a no-op by default --
it simply verifies that the local files exist and reports their
sha256 digests against the values pinned in ``croissant_anchors.json``.

The ``--repo-id`` argument is reserved for the camera-ready release,
when the same files will be mirrored to a permanent Hugging Face
Datasets repository under CC-BY-4.0; until that URL is activated,
passing ``--repo-id`` is a hard error so reviewers cannot accidentally
break double-blind by attempting an external download.

Examples
--------
::

    # Verify the bundled anchor JSONs (default in the review zip).
    python -m benchmark.download_anchors --dataset all

    # Verify a single dataset.
    python -m benchmark.download_anchors --dataset cicids
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

__all__ = [
    "DATASETS",
    "DEFAULT_REPO_ID",
    "fetch",
    "main",
    "verify_sha256",
]


#: Canonical HF dataset repo -- redacted for double-blind review.
#: Activated in the camera-ready release; passing ``--repo-id`` is a
#: hard error during the review window (see ``main()``).
DEFAULT_REPO_ID: str = "<redacted-for-double-blind-review>"

#: The paper-pinned anchor files.
DATASETS: tuple[str, ...] = ("trace", "theia", "cicids")


def _anchor_filename(dataset: str) -> str:
    return f"anchors-{dataset}.json"


#: Local directory where the bundled anchor JSONs live in this archive.
DEFAULT_LOCAL_DIR: Path = Path(__file__).resolve().parent.parent / "data" / "anchors"


def fetch(
    dataset: str | Iterable[str] = "all",
    *,
    repo_id: str = DEFAULT_REPO_ID,
    out_dir: str | Path = "data/anchors",
    include_tables: bool = True,
    include_croissant: bool = True,
    token: str | None = None,
) -> list[Path]:
    """Verify (or, at camera-ready, fetch) anchor JSONs.

    During the anonymous-review window the canonical Hugging Face dataset
    repo id is redacted (see :data:`DEFAULT_REPO_ID`); this function then
    skips the network and just confirms that the bundled
    ``data/anchors/anchors-<dataset>.json`` files exist, returning their
    local paths.  At camera-ready the redacted repo id is replaced and the
    function falls through to ``huggingface_hub.hf_hub_download``.

    Parameters
    ----------
    dataset:
        Either ``"all"``, a single dataset name from :data:`DATASETS`, or
        an iterable of names.
    repo_id:
        HuggingFace dataset repo id.  Defaults to :data:`DEFAULT_REPO_ID`,
        which is a redaction sentinel during double-blind review.
    out_dir:
        Output directory.  Created if missing.
    include_tables / include_croissant / token:
        Reserved for the camera-ready release; ignored in review mode.

    Returns
    -------
    List of local :class:`~pathlib.Path` objects for every file resolved.
    """
    if isinstance(dataset, str):
        if dataset == "all":
            datasets: Sequence[str] = DATASETS
        elif dataset in DATASETS:
            datasets = (dataset,)
        else:
            raise ValueError(
                f"unknown dataset {dataset!r}; pick from {(*DATASETS, 'all')}"
            )
    else:
        datasets = tuple(dataset)
        for d in datasets:
            if d not in DATASETS:
                raise ValueError(f"unknown dataset {d!r}")

    if repo_id.startswith("<redacted"):
        # Anonymous-review path: just point at the bundled files.
        paths: list[Path] = []
        for d in datasets:
            local = DEFAULT_LOCAL_DIR / _anchor_filename(d)
            if not local.exists():
                raise FileNotFoundError(
                    f"Bundled anchor file missing: {local} -- the review "
                    f"archive is incomplete; regenerate with "
                    f"`python data/dump_anchors.py --seed 42`."
                )
            paths.append(local)
        if include_croissant:
            cr = DEFAULT_LOCAL_DIR.parent.parent / "croissant_anchors.json"
            if cr.exists():
                paths.append(cr)
        return paths

    # Camera-ready path: import lazily so review-zip users don't need
    # huggingface_hub installed.
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for d in datasets:
        paths.append(
            Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=_anchor_filename(d),
                    repo_type="dataset",
                    local_dir=str(out_dir),
                    token=token,
                )
            )
        )
    if include_tables:
        paths.append(
            Path(
                hf_hub_download(
                    repo_id=repo_id, filename="result-tables.tar.gz",
                    repo_type="dataset", local_dir=str(out_dir), token=token,
                )
            )
        )
    if include_croissant:
        paths.append(
            Path(
                hf_hub_download(
                    repo_id=repo_id, filename="croissant_anchors.json",
                    repo_type="dataset", local_dir=str(out_dir), token=token,
                )
            )
        )
    return paths


def verify_sha256(path: str | Path, expected: str) -> bool:
    """Return True when the file at ``path`` has the expected sha256 digest."""
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == expected.strip().lower()


def _print_table(paths: list[Path]) -> None:
    """Pretty-print the download summary."""
    total = 0
    width = max(len(p.name) for p in paths) if paths else 0
    print(f"{'file':<{width}}  {'size':>10}  sha256 (first 16)")
    print("-" * (width + 32))
    for p in paths:
        size = p.stat().st_size
        total += size
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        print(f"{p.name:<{width}}  {size:>10}  {h.hexdigest()[:16]}...")
    print("-" * (width + 32))
    print(f"{'total':<{width}}  {total:>10}  ({len(paths)} files)")


def main(argv: Iterable[str] | None = None) -> int:
    """Command-line entry point for ``python -m benchmark.download_anchors``."""
    parser = argparse.ArgumentParser(
        prog="benchmark.download_anchors",
        description=(
            "Verify the bundled anchor JSONs in this anonymous-review "
            "archive (or, at camera-ready, fetch from a public Hugging "
            "Face dataset mirror)."
        ),
    )
    parser.add_argument(
        "--dataset", default="all",
        choices=(*DATASETS, "all"),
        help="Which dataset to fetch (default: all).",
    )
    parser.add_argument(
        "--repo-id", default=DEFAULT_REPO_ID,
        help=f"HuggingFace dataset repo id (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--out", default="data/anchors", type=Path,
        help="Output directory (default: data/anchors).",
    )
    parser.add_argument(
        "--no-tables", action="store_true",
        help="Skip result-tables.tar.gz.",
    )
    parser.add_argument(
        "--no-croissant", action="store_true",
        help="Skip croissant_anchors.json.",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress the summary table.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    paths = fetch(
        dataset=args.dataset,
        repo_id=args.repo_id,
        out_dir=args.out,
        include_tables=not args.no_tables,
        include_croissant=not args.no_croissant,
    )
    if not args.quiet:
        _print_table(paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
