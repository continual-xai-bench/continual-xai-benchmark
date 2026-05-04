# Continual-XAI Benchmark

> Anonymous double-blind submission to NeurIPS 2026 Evaluations & Datasets
> Track. Author identity is intentionally redacted from this archive.
> Permanent code + dataset URLs are activated at camera-ready.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Data License: CC-BY-4.0](https://img.shields.io/badge/Data-CC--BY--4.0-blue.svg)](./LICENSE-DATA)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

A benchmark and evaluation protocol for **attribution stability** in
continual learning on temporal provenance graphs, and a reference
method (`DER++A`) that extends Dark Experience Replay with a
fully-differentiable attribution-consistency regularizer.

Companion to the NeurIPS 2026 submission *"Continual-XAI Benchmark:
Attribution-Stability Evaluation Protocol for Temporal Graph Anomaly
Detection under Concept Drift"* (Evaluations & Datasets Track).

## What is measured

1. **Attribution-stability** &nbsp; `S = cos(a_t, a_{t+1})` &nbsp; on a
   held-out anchor set (TRACE 412 &nbsp;+ &nbsp;THEIA 424 &nbsp;+ &nbsp;CICIDS 500
   = **1,336 anchors**) between consecutive continual-learning windows.
2. **Attribution-mass degeneracy filter** &nbsp; `M = mean‖a‖₂`, flagged as
   degenerate when `M < M* = 0.5 · M_static`.  The threshold factor 0.5
   is **pre-specified** and frozen before any adaptive method is
   evaluated.
3. **Detection quality under drift** &nbsp; PR-AUC and Recall@1%FPR on the
   held-out validation window, to keep the attribution analysis
   anchored to a task that the downstream security operator actually
   cares about.
4. **Full statistical protocol** &nbsp; paired Wilcoxon + Bonferroni (α/n),
   paired bootstrap 95 % CIs (10 000 resamples), Hodges–Lehmann
   location shifts, rank-biserial effect sizes, Friedman χ² across 16
   seeds.

## Layout

```
.
├── benchmark/              # Core evaluation code (MIT)
│   ├── anchors.py          # Anchor schema + cosine stability S
│   ├── degeneracy.py       # M-mass + M* threshold rule
│   ├── stats.py            # Wilcoxon, bootstrap, HL, rank-biserial, Friedman
│   ├── repro.py            # `python -m benchmark.repro`
│   └── download_anchors.py # HuggingFace fetcher
├── methods/                # Continual-learning + XAI method specs (MIT)
│   ├── der_pp_a.py         #   DER++A (proposed)
│   ├── der_pp.py der_pp_ig.py der_pp_r.py
│   ├── ewc.py si.py mas.py a_gem.py
│   ├── naive.py static.py per_window.py
│   └── tgn.py              #   Shared TGN backbone config
├── data/                   # Dataset preprocessing (MIT)
│   └── preprocess_cicids.py
├── tables/                 # Source-of-truth result tables (CC-BY-4.0)
│   ├── main_results_*.tex  # Headline per-dataset results
│   ├── wilcoxon_*.tex      # Paired Wilcoxon, Bonferroni-corrected
│   ├── pairwise_summary.tex  # HL + rank-biserial
│   └── *.csv               # Machine-readable mirrors
├── tests/                  # Pytest smoke tests
├── croissant_anchors.json  # Croissant v1.0 metadata (CC-BY-4.0)
├── LICENSE                 # MIT (code)
├── LICENSE-DATA            # CC-BY-4.0 (anchors, tables, Croissant)
└── pyproject.toml
```

## Install

```bash
# From the anonymous-review archive (this directory):
cd continual-xai-benchmark-anon
pip install -e .                 # core (CPU-only statistical path)
pip install -e '.[torch]'        # add PyTorch / torch-geometric for training
pip install -e '.[test,dev]'     # add tests + ruff + mypy
```

Python 3.10+.  Core dependencies are lightweight
(`numpy`, `scipy`, `pandas`, `huggingface_hub`).

## Five-minute start

Re-derive every statistical claim in `tables/*.tex` from the archived
per-seed CSVs — no GPU, no torch:

```bash
# Anchors + tables ship pre-bundled in this archive under data/anchors/
# and tables/, so no remote download is needed for the review zip.
continual-xai-repro --verify-stats --dataset all
```

Expected output: a JSON audit trail confirming that each
`main_results_<dataset>.csv` parses, matches the paper-pinned anchor
size, and lists ≥ 3 methods.

## Statistical API

```python
from benchmark.stats import pairwise_report, friedman_omnibus

data = {
    "der_pp_a": [0.88, 0.85, 0.91, ...],   # 16 seeds
    "der_pp":   [0.76, 0.72, 0.79, ...],
    "naive":    [0.51, 0.47, 0.55, ...],
}

# Friedman omnibus across all methods
print(friedman_omnibus(data))

# DER++A vs. every other method: paired Wilcoxon + bootstrap CI
for r in pairwise_report(data, target="der_pp_a"):
    print(f"{r.method_b:10s}  Δ = {r.mean_diff:+.3f}  "
          f"95 % CI [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]  "
          f"HL = {r.hodges_lehmann:+.3f}  "
          f"r_rb = {r.rank_biserial:+.3f}  "
          f"p = {r.wilcoxon_p:.2e}")
```

## Attribution stability API

```python
from benchmark.anchors import load_anchors, mean_stability

anchors = load_anchors("data/anchors/anchors-trace.json")
anchors.validate(strict=True)        # enforces the 412-anchor invariant

# attrs_t / attrs_t1 are [(edge_id, np.ndarray), ...] pairs produced
# by the training-loop at consecutive continual-learning windows.
stats = mean_stability(attrs_t, attrs_t1)
print(stats["mean_stability"], stats["n_common"])
```

## Attribution-mass degeneracy filter

```python
from benchmark.degeneracy import attribution_mass, verdict

m_static = attribution_mass(static_attributions)     # M_static ceiling
verdicts = verdict(
    methods={"der_pp_a": 0.259, "naive": 0.047, "der_pp": 0.265},
    m_static=m_static,       # M* = 0.5 * M_static pre-specified
)
for v in verdicts:
    print(v.as_row())        # → {"method": ..., "M": ..., "M_star": ..., "degenerate": ...}
```

## Full end-to-end training (GPU-bound)

The TGN backbone + attribution training loop lives in the companion
research repository pinned in paper Appendix A (commit hash and H100
environment documented there).  This repo ships:

1. **Method specs** (`methods/*.py`) – hyper-parameters + citations +
   mathematical descriptions.  The training loop consumes these specs.
2. **Archived per-seed results** (`tables/`) – sufficient to reproduce
   every numeric claim in the paper on CPU.
3. **Preprocessing** (`data/preprocess_cicids.py`) – turns the raw UNB
   CIC flow CSVs into a TGN-ready edge table.

To run the full training rerun end-to-end (≈ 16 GPU-hours on 4×80 GB
H100), clone the research repository at the commit pinned in App. A
and follow its README.

## Datasets

| Dataset    | Anchors | Raw source (obtain separately) | License |
| ---------- | ------- | ------------------------------ | ------- |
| DARPA TRACE    | 412 | [DARPA Transparent Computing Engagement 3](https://github.com/darpa-i2o/Transparent-Computing)  | research-only |
| DARPA THEIA    | 424 | [DARPA Transparent Computing Engagement 3](https://github.com/darpa-i2o/Transparent-Computing)  | research-only |
| CICIDS2017     | 500 | [UNB CIC Intrusion-Detection 2017](https://www.unb.ca/cic/datasets/ids-2017.html)                | research-only |

The held-out anchors + result tables + Croissant metadata are bundled
inline in this anonymous-review archive under `data/anchors/`,
`tables/`, and `croissant_anchors.json` (all under **CC-BY-4.0**).
At camera-ready they are mirrored to a permanent Hugging Face Datasets
repo and a Zenodo DOI; the URLs are activated post-acceptance. Raw
traffic captures are **not** redistributed – acquire them under their
upstream licenses and preprocess with `data/preprocess_cicids.py`
(CICIDS) or the ProvCTDG pipeline (DARPA-TC). To regenerate the
anchor JSONs from your own preprocessed graphs, run
`python data/dump_anchors.py --data-root /path/to/processed --seed 42`.

## Known limitations

1. Two of three datasets (TRACE, THEIA) come from a single red-team
   program (DARPA TC) and share benign-traffic profiles; external
   validity is partial.  CICIDS2017 is included to widen coverage.
2. Attribution targets (`grad*input`, Integrated Gradients) are
   explainer-specific; transfer to other saliency families is
   rank-level, not magnitude-level (see §4.4 IG ablation).
3. Anchors assume the 5-window protocol with window indices 1..5;
   alternative schedules invalidate the numeric stability thresholds.
4. The pre-specified degeneracy threshold `M* = 0.5 · M_static` is
   calibrated on the Static baseline of this benchmark; not
   guaranteed to generalise beyond TGN backbones.
5. PR-AUC on TRACE is < 0.01 for 12 of 13 methods (DER++R is the sole
   ≈ 0.02 outlier); TRACE results are a **methodological stress
   test**, not evidence of deployment readiness.

## Citing

```bibtex
@inproceedings{anonymous2026continualxai,
  title     = {Continual-XAI Benchmark: Attribution-Stability Evaluation Protocol
               for Temporal Graph Anomaly Detection under Concept Drift},
  author    = {{Anonymous Author(s)}},
  booktitle = {Advances in Neural Information Processing Systems
               (NeurIPS 2026 Evaluations \& Datasets Track) -- under review},
  year      = {2026}
}
```

## Licensing

| Artifact                                        | License                                                     |
| ----------------------------------------------- | ----------------------------------------------------------- |
| Code (`benchmark/`, `methods/`, `data/`, tests) | MIT (see [`LICENSE`](./LICENSE))                            |
| Anchor JSONs (`data/anchors/*.json`)            | CC-BY-4.0 (see [`LICENSE-DATA`](./LICENSE-DATA))            |
| Result tables (`tables/*.tex`, `*.csv`)         | CC-BY-4.0                                                   |
| Croissant metadata (`croissant_anchors.json`)   | CC-BY-4.0                                                   |
| DARPA-TC raw data                               | *Not redistributed* — obtain under the DARPA TC research license |
| CICIDS2017 raw data                             | *Not redistributed* — obtain under the UNB CIC research license  |

## Contributing

Bug reports and reproducibility issues: please open an issue.
Method-submission PRs are welcome – follow the `methods/*.py` pattern
(subclass `MethodSpec` / `ReplaySpec` / `RegularizerSpec`) and attach
seed-averaged results plus a paired Wilcoxon vs. `DER++A` on at least
one of the three datasets.
