# Data

Raw and intermediate data are **not committed** to this repository (see
`.gitignore`). This folder defines the expected local layout.

## `data/raw/`
Place the NASA N-CMAPSS HDF5 files here, unmodified as downloaded from the
NASA PCoE Data Repository ("Turbofan Engine Degradation Simulation-2",
2021). All 9 usable files are needed for a real run — the layout below
previously showed only the example file; the real training/compression/H1
runs used all 9:

```
data/raw/
├── N-CMAPSS_DS01-005.h5
├── N-CMAPSS_DS02-006.h5
├── N-CMAPSS_DS03-012.h5
├── N-CMAPSS_DS04.h5
├── N-CMAPSS_DS05.h5
├── N-CMAPSS_DS06.h5
├── N-CMAPSS_DS07.h5
├── N-CMAPSS_DS08a-009.h5
└── N-CMAPSS_DS08c-008.h5
```
(A 10th file, `N-CMAPSS_DS08d-010.h5`, was found truncated at NASA's own
source and is excluded — see `docs/model-card.md`.)

## `data/interim/`
Cleaned/normalized/augmented intermediates produced by
`src/edge_fault_dx/data/preprocessing.py` — safe to delete and
regenerate.

## `data/processed/`
Final time-ordered train/validation/test splits consumed directly by
`src/edge_fault_dx/training/train.py`. Real confirmed output: 710,036
training windows + 175,177 validation windows (885,213 total), 28 input
channels per window (X_s + X_v, 14 each), length 50.

**Note on where the real run's data actually lives:** the notebooks that
produced the confirmed Phase 1–4/H1 results (`notebooks/`) ran on Google
Colab against a Google-Drive-mounted data directory, not this repo's
local `data/` folder — model checkpoints (trial 13 baseline, pruned,
recovered, PTQ, and QAT variants at 20/40/60%) and windowed `.npz` files
exist there, not committed to this git repo (too large, and not yet
synced locally). This folder defines the expected *local* layout for
re-running the pipeline, not an inventory of files already produced.

## Jetson-Bench logs
On-device latency/power logs generated during Phase 6 (benchmarking) are
written to `results/tables/jetson_bench/` rather than `data/`, since
they're a research output, not an input dataset. **Phase 6 has not
started, so no Jetson-Bench logs exist yet.**
