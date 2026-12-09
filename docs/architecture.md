# System / Pipeline Architecture

This document connects the repository's code layout to the six-phase
research methodology in
[`docs/praxis/06-methodology-graphical-model.md`](praxis/06-methodology-graphical-model.md).

```
 N-CMAPSS (.h5)                     Jetson Nano
      │                                  ▲
      ▼                                  │
 src/edge_fault_dx/data/            deployment/jetson/
  loaders.py, preprocessing.py       tegrastats_logger.py
      │                                  ▲
      ▼                                  │
 src/edge_fault_dx/models/          src/edge_fault_dx/deployment/
  ma1dcnn.py  ──train.py──►          export_onnx.py → tensorrt_build.py
  (workstation baseline,                              → inference_server.py
   Optuna-tuned)                          ▲
      │                                   │
      ▼                                   │
 src/edge_fault_dx/compression/           │
  pruning.py, quantization.py  ───────────┘
  (→ eo_ma1dcnn.py)
      │
      ▼
 src/edge_fault_dx/evaluation/
  metrics.py (accuracy, macro-precision, recall, F1, ROC-AUC)
  noise_robustness.py (SNR sweep)
```

| Pipeline stage | Code | Notebook | Config | Status |
|---|---|---|---|---|
| 1. Collect data / set up hardware | `src/edge_fault_dx/data/loaders.py` | `notebooks/01_eda.ipynb`, `notebooks/loaders.ipynb` | — | **Done** — 9/10 files usable, 44,262,110 labeled rows |
| 2. Preprocess / augment | `src/edge_fault_dx/data/preprocessing.py`, `windowing.py` | `notebooks/01_eda.ipynb`, `notebooks/preprocessing.ipynb`, `notebooks/windowing.ipynb` | `configs/baseline.yaml` | **Done** — 710,036 train / 175,177 val windows |
| 3. Train baseline MA1DCNN | `src/edge_fault_dx/models/ma1dcnn.py`, `training/train.py`, `training/optuna_search.py` | `notebooks/02_baseline_training.ipynb`, `03_optuna_tuning.ipynb` | `configs/baseline.yaml`, `configs/optuna.yaml` | **Done** — trial 13 confirmed macro-F1 0.8440/0.8401 |
| 4. Compress (prune + quantize) | `src/edge_fault_dx/compression/pruning.py`, `quantization.py` | `notebooks/04_compression_pruning_quant_with_section_10_quantization.ipynb` | `configs/compression.yaml` | **Done** — 20/40/60% pruning + PTQ/QAT, all QAT variants pass retention bar |
| 5. Evaluate vs. hypotheses | `src/edge_fault_dx/evaluation/metrics.py`, `noise_robustness.py` | `notebooks/04_compression_pruning_quant_with_section_10_quantization.ipynb`, `notebooks/h1_standard_cnn_and_noise_robustness.ipynb`, `notebooks/section11_standalone_step6.ipynb` | — | **Partial** — H1 tested: absolute floor not met; controlled noise-robustness comparison not statistically significant (p = 0.7810). H2/H3 blocked on stage 6. |
| 6. Deploy / benchmark on Jetson | `src/edge_fault_dx/deployment/*`, `deployment/jetson/tegrastats_logger.py` | `notebooks/05_jetson_benchmarking.ipynb` (not yet created) | `configs/jetson_deploy.yaml` | **Not started** |

Real results from stage 3–5 are currently recorded in `praxis_writeup.docx`
and `math_foundations_phases1-4_h1.docx` (and cross-checked against the
notebooks' own executed cell output) rather than in `results/tables/` —
see [`results/README.md`](../results/README.md) for that gap. Once stage 6
runs, its outputs land in `results/tables/` and `results/figures/` and are
summarized in the performance report deliverable (`results/reports/`).
