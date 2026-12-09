# Notebooks

Exploratory / interactive companions to `src/edge_fault_dx/`, numbered to
match the six methodology phases. Status reflects what has actually been
run, not just written — see
[`README.md`](../README.md#current-status-as-of-november-2026) for the
project-wide summary.

| Notebook | Phase | Status |
|---|---|---|
| `N_CMAPSS_Example_data_loading_and_exploration.ipynb`, `Uploaded_NCMAPSS_dataset_to_google_drive.ipynb` | 1: data acquisition | Done |
| `01_eda.ipynb`, `loaders.ipynb` | 1: EDA, label construction | Done — 44,262,110 labeled rows across all 9 usable files |
| `preprocessing.ipynb`, `windowing.ipynb` | 2: preprocess, augment, window | Done — 710,036 train / 175,177 val windows |
| `02_baseline_training.ipynb` | 3: workstation baseline MA1DCNN | Done — trial 13 confirmed macro-F1 0.8440/0.8401 |
| `03_optuna_tuning.ipynb` | 3: Optuna hyperparameter search | Done — 30 real trials, NSGA-II (Optuna's multi-objective default) |
| `04_compression_pruning_quant_with_section_10_quantization.ipynb` | 4–5: pruning, INT8 quantization, evaluation | Done — 20/40/60% pruning + PTQ/QAT, all QAT variants pass retention bar |
| `section11_standalone_step6.ipynb` | 4: final QAT checkpoint benchmarking | Done — real size/latency benchmarks (CPU, not Jetson) |
| `h1_standard_cnn_and_noise_robustness.ipynb` | 5: H1 comparative/noise-robustness test | Done — confounded run (t=9.8485, p=0.0000) corrected with a controlled re-test (t=0.2834, p=0.7810, not significant) |
| `05_jetson_benchmarking.ipynb` | 6: on-device latency/power benchmarking | **Not yet created — Phase 6 not started** |

Notebooks are for exploration only — reusable logic belongs in
`src/edge_fault_dx/` so it's tested and importable from `scripts/`.
