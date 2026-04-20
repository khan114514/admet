# QSAR Maintenance Benchmark

This project is a standalone scaffold for the JCIM paper direction in
`JCIM_Paper_Skeleton_QSAR_Maintenance.docx`.

The benchmark framing is intentionally different from the existing
`admet-cl-project`:

- `admet-cl-project`: cross-endpoint continual learning
- `qsar-maintenance-benchmark`: single-endpoint temporal maintenance

The goal here is to answer a practical maintenance question:

> For a production QSAR model that receives new data over time, when is
> warm-start updating enough, when is replay better, and when is full
> retraining necessary?

## Current Scope

This scaffold provides:

- temporal dataset preparation from a raw endpoint table
- year-based time-window construction
- lightweight molecular features from SMILES
- chemistry drift metrics per update window
- maintenance baselines:
  - `full_retrain`
  - `warm_start`
  - `random_replay`
  - `scaffold_replay`
  - `ensemble`
- per-step and aggregate result export

This first implementation is deliberately narrow:

- one endpoint at a time
- one model family per run
- classification or regression, but not mixed in the same run
- public-data temporal benchmarking before any custom method work

## Layout

- `configs/`: runnable JSON configs
- `data/raw/`: raw endpoint tables
- `data/prepared/`: prepared temporal benchmark tables
- `results/runs/`: benchmark run outputs
- `scripts/`: entrypoints
- `src/qsar_maintenance_benchmark/`: package code

## Recommended Environment

```powershell
cd E:\单细胞+持续学习\qsar-maintenance-benchmark
conda activate pytorch-new
python -m pip install -r .\requirements.txt
```

If `rdkit` is already available through conda, keep using that build.

## Input Schema

The raw endpoint table is expected to contain at least:

- `smiles`
- `label`
- `publication_year`

Optional but recommended:

- `sample_id`
- `endpoint`

For ChEMBL-derived work, the real target is a cleaned single-endpoint table
exported from ChEMBL with one row per molecule-assay outcome and an explicit
publication year.

## Minimal Toy Workflow

1. Prepare the toy temporal table:

```powershell
python .\scripts\prepare_temporal_qsar_dataset.py `
  --input .\data\raw\toy_hERG_like.csv `
  --output .\data\prepared\toy_hERG_like_temporal.tsv `
  --summary-output .\data\prepared\toy_hERG_like_temporal.summary.json `
  --endpoint-value toy_hERG `
  --feature-method ecfp `
  --num-features 256 `
  --window-span-years 2 `
  --holdout-years 1 `
  --test-fraction 0.25 `
  --random-seed 11
```

2. Run the maintenance benchmark:

```powershell
python .\scripts\run_maintenance_benchmark.py `
  --config .\configs\toy_temporal_benchmark.json `
  --tag smoke
```

3. Inspect outputs under `results/runs/`.

## ChEMBL Path

The intended real-data workflow is:

1. Export or construct a cleaned single-endpoint ChEMBL table.
2. Prepare a temporal table with `prepare_temporal_qsar_dataset.py`.
3. Run `run_maintenance_benchmark.py`.
4. Aggregate endpoint-level outputs across multiple endpoints into the paper
   tables and figures.

## What To Build Next

This scaffold is enough to start the paper line, but the first real project
milestones are still data dependent:

1. Select 3 pilot endpoints from ChEMBL.
2. Validate that publication-year splits produce real temporal drift.
3. Confirm whether replay matches full retrain under a fixed history budget.
4. Expand to 8-12 endpoints only after the pilot is stable.
