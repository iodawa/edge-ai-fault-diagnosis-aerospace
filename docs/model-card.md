# Model Card — E-O MA1DCNN
Following the structure of Mitchell et al. (2019), *Model Cards for Model
Reporting*.
## Status (as of December 2026)
Baseline training, structured pruning, and INT8 quantization (Model
details below) have been run for real and their results confirmed. The
seven models (baseline, recovered20/40/60 in FP32, qat20/40/60 with an
INT8 trunk) were exported to ONNX, verified, and run on a Jetson Orin
Nano 8GB Super (JetPack 7.2.1, TensorRT 10.16.2.10, ONNX Runtime 1.31.1
built from source on the board). Measured on the Jetson so far: parity
with PyTorch on the validation windows, and latency under the plan's
protocol (H2, **not supported** — see Metrics), and energy and power
draw (H3, **not supported** — see Metrics). **Not yet done:** the final
Step 10 comparison. Details:
Section 4.7 of the praxis write-up and
`deliverables/methods_deviation_qat_int8_tensorrt.docx`. See also
[`README.md`](../README.md#current-status-as-of-november-2026).
## Model details
- **Architecture:** MA1DCNN — three 1D conv blocks, a Channel Attention
  Module (CAM, squeeze-and-excitation style) and an Elementwise Attention
  Module (EAM, 1×1-conv + sigmoid gate), global average pooling, and a
  fully-connected classification head. 66,534 total parameters (55,904
  conv trunk + 8,481 CAM/EAM + 2,149 FC head), confirmed from
  `src/edge_fault_dx/models/ma1dcnn.py`. The edge-optimized variant
  (E-O MA1DCNN) is this same architecture after structured channel
  pruning + INT8 quantization — it is not a separate architecture file.
- **Baseline:** Full-precision MA1DCNN (trial 13) trained on a workstation
  GPU, hyperparameters tuned with a 30-trial Optuna multi-objective search
  (`optuna_search.py`; no sampler was pinned in code, so Optuna's own
  documented default for a multi-objective study applies — NSGA-II, not
  TPE, which is the single-objective default). Confirmed macro-F1 = 0.8440
  (two independent re-runs through `train.py`, agreeing with the original
  search's own 0.8375 within 0.0075); a separate production-CLI checkpoint
  run confirmed 0.8401.
- **Compression:** Structured L1-norm channel pruning at **20/40/60%**
  channel ratios (not 25/50/75% — see `src/edge_fault_dx/compression/
  pruning.py`'s real constants), each fine-tune-recovered against a
  retention bar of baseline − 0.05 (0.7940), then INT8 quantization —
  static post-training quantization (PTQ) first, quantization-aware
  training (QAT) fallback when PTQ misses the bar. Currently implemented
  as PyTorch eager-mode quantization (`fbgemm` backend, CPU). On the
  Jetson, TensorRT 10.16.2.10 compiled the four FP32 models (baseline and
  the three recovered models) but **could not build the three QAT
  models** (parser error: unsupported UINT8 input); those ran with the
  ONNX Runtime CUDA provider instead.
- **Format:** PyTorch checkpoint (`.pt`) and seven ONNX files (verified
  by size and SHA-256 on the Jetson). TensorRT engines are built at run
  time for the FP32 models only.
## Intended use
- **Primary use:** Real-time, on-device fault classification for aircraft
  turbofan engine components during flight operations, running on
  resource-constrained edge hardware (NVIDIA Jetson Orin Nano class;
  tested on the Orin Nano 8GB Super).
- **Primary users:** Aerospace maintenance teams / onboard health
  monitoring systems.
- **Out of scope:** Direct flight-control or autonomous shutdown
  decisions — outputs are decision-support for maintenance workflows, not
  a substitute for certified flight-safety systems. Sub-threshold
  confidence outputs are routed to human review, not acted on
  automatically.
## Training data
NASA N-CMAPSS, 9 sub-datasets (DS01, DS02, DS03, DS04, DS05, DS06, DS07,
DS08a, DS08c), matching the scope used in Akindoju (2025). 69,900,301
combined records (dev + test), 60 engine units (dev split; unit IDs
restart per file, not globally unique). A 10th file, DS08d, was found
truncated at NASA's own source and excluded — see
[`deliverables/ds08d_finding_and_sources.docx`](../deliverables/ds08d_finding_and_sources.docx).
Labels are derived as five independent binary flags per row (fan_fail,
lpc_fail, hpc_fail, hpt_fail, lpt_fail), assigned via a documented
per-file fault-code-to-component mapping combined with an RUL ≤ 30
cycle "imminent failure" threshold, following Akindoju (2025), Table
4.1. See [`docs/praxis/07-data-sources.md`](praxis/07-data-sources.md)
and [`docs/data-dictionary.md`](data-dictionary.md).
## Metrics
| Metric | Baseline (FP32, workstation) | Edge target | Current real result |
|---|---|---|---|
| Accuracy (Akindoju, 2025, reference point — different model/run) | 98.16% | ≥ 93.25% relative | n/a — this project reports macro-F1 (below), not subset accuracy, as its primary metric |
| **Macro-F1 (this project's confirmed metric)** | — | ≥ 93.25% relative to 98.16% | **0.8440 / 0.8401 confirmed — below floor** |
| Macro-precision (trial 13, threshold 0.4215) | TBD | within 5% of baseline | ≈ 0.75–0.77 across real re-runs |
| Macro-recall (trial 13, threshold 0.4215) | TBD | within 5% of baseline | ≈ 0.94–0.96 across real re-runs |
| Hamming loss | TBD | within 5% of baseline | Not separately reported yet |
| Jaccard index (multi-label) | TBD | within 5% of baseline | Not separately reported yet |
| ROC-AUC | TBD | report alongside accuracy | Not computed (not used by this project's real training/eval loop) |
| Noise-robustness, architecture-controlled (paired t-test) | — | MA1DCNN advantage expected | **Tested, not significant** — controlled p = 0.7810 (confounded first run was p = 0.0000, traced to a compression-method mismatch, not architecture) |
| Inference latency (CPU, Colab, batch 1 — earlier, not Jetson) | — | ≥ 25% reduction vs. FP32, on Jetson | 20% QAT: p50 0.485 ms; 40% QAT: 0.481 ms; 60% QAT: 0.461 ms (real benchmarks, wrong hardware target) |
| **Inference latency (Jetson Orin Nano 8GB Super, batch 1, preprocessing included, 25 W, clocks locked; 1,000 timings per configuration)** | FP32 baseline: 0.324 ms (TensorRT, TF32 allowed), 0.731 ms (CUDA) | ≥ 25% reduction vs. FP32 (H2) | **Not met — H2 not supported.** Best cut 9.0% (recovered60, TensorRT, TF32 allowed; 95% interval 8.7% to 9.2%), 2.1% with TF32 off. QAT models 18.4% to 29.3% slower than the FP32 baseline on CUDA (TensorRT cannot build them) |
| Jetson vs. PyTorch parity (validation windows, 875,885 decisions) | PyTorch logits | Same decisions | Macro-F1 within 0.0001 of PyTorch in every run; 0 to 180 decisions flipped (TensorRT with TF32 off: 0). qat60 mean logit difference 0.0187, above its 0.01 limit, traced to PyTorch INT8 backend differences |
| Energy / inference (Jetson Orin Nano 8GB Super, batch 1, 25 W, INA3221 VDD_IN rail via tegrastats, idle 6.847 W subtracted; 5 repeats of 20 s per model) | uncompressed baseline, same provider and TF32 setting | ≥ 20% reduction | **Not met — H3 not supported.** Primary comparison (TensorRT, TF32 allowed): best net-energy cut is recovered60 at −18.6% (95% interval −20.0% to −17.2%); total energy falls by at most 9.7%. Closest case anywhere: TensorRT, TF32 off, recovered60, −19.9% (−21.5% to −18.4%), whose interval does not clear −20%. QAT models (CUDA only) use more energy than the baseline: +9% to +39% net, +18% to +32% total |
| Power draw (Jetson Orin Nano 8GB Super, same run) | uncompressed baseline, same provider and TF32 setting | ≥ 3% reduction | **Not met in the primary comparison:** best is recovered60 at −1.9% (−2.3% to −1.6%). One secondary row reaches it: TensorRT, TF32 off, recovered60, −3.3% (−3.6% to −3.1%), one of 36 threshold checks, and not repeated in a first run made in a different clock state (−2.7%). Baseline draws about 8.1 to 8.4 W under load against 6.847 W idle |
## Limitations
- N-CMAPSS is a synthetic simulation; it lacks real in-flight sensor
  noise, creating a synthetic-to-reality gap.
- None of the 9 source files contains a native multi-label fault flag;
  labels are derived from a documented fault-code-to-component mapping
  and an RUL ≤ 30 threshold rather than measured directly, so labeling
  accuracy is bounded by how well that threshold and mapping reflect
  the underlying simulation.
- A 10th file, DS08d, was excluded after being found corrupted at
  NASA's own hosted source — confirmed via two independent extraction
  methods and a checksum test against the archive's own record, not an
  issue with this project's download or extraction process. See
  [`deliverables/ds08d_finding_and_sources.docx`](../deliverables/ds08d_finding_and_sources.docx)
  for the full investigation.
- Onboard INA3221 power sensing carries bias and ambient-temperature
  sensitivity. In the H3 run the sensor was logged ten times a second
  but its value changed only about once a second, so each 20 s block
  rests on only a few different values (about 4 on average, range 1 to 11). Idle power was measured once,
  at the start. A Kill-A-Watt P4400 wall meter was used as a
  plausibility check: it read about 1.5 times the sensor (10.6 W
  against 6.847 W at idle, 12.2 W against 8.161 W under load), which is
  expected because it also counts the carrier board, fan and adapter
  losses; the two moved in the same direction. The meter's kWh display
  steps in 10 Wh, too coarse to compare session energy.
- Thermal throttling / background processes on the Jetson Orin Nano can
  add latency-measurement variance. The H2 run locked the clocks at 25 W
  and temperatures rose by under 1.5 °C, but it was one session.
- Results are benchmark-validated on synthetic data pending real-sensor
  confirmation.
- The confirmed baseline macro-F1 (0.8440 / 0.8401) is below the 93.25%
  floor required relative to Akindoju's (2025) 98.16% accuracy baseline —
  an upstream gap this project's compression and noise-robustness work
  does not close, since it sits before compression in the pipeline.
- Compression and quantization accuracy results above are measured on
  PyTorch eager-mode INT8 (CPU, `fbgemm`) and checked for parity on the
  Jetson. The Jetson latency run times a blocking `session.run()` with
  preprocessing included, but not sensor read or window assembly, and
  uses no CUDA events. The QAT models could not be built by TensorRT, so
  they were measured on CUDA only. Energy and power on the Jetson (H3)
  come from one reported session (run 2, 14 December 2026) of five
  repeats per setting. The clocks were read at CPU 1,728 MHz and GPU
  1,020 MHz (the H2 setting) about an hour before the run; the run's own
  state file did not record them. An earlier full run, made in a different clock
  state (CPU 1,344 MHz, GPU 918 MHz, 4 GPU units, which differs from the
  H2 run), gave results within 1.7 points of net energy for 16 of 18
  comparisons and the same verdict; it is described in the results
  document and not used for the verdict. The QAT models ran on CUDA
  only, so the INT8 models were not compared on TensorRT.
## Ethical / safety considerations
Sub-threshold-confidence predictions must degrade to human review rather
than silently passing through, so that speed gains never risk an
unverified false negative reaching the cockpit.
