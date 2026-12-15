# Results

- `figures/` — generated plots (accuracy/latency/energy comparisons,
  noise-robustness curves).
- `tables/` — generated CSV/Markdown tables, including the raw on-device
  Jetson results in `tables/h2_results/` and `tables/h3_results/`
  (described below).
- `reports/` — the performance report and power/energy comparison
  deliverables named in `docs/praxis/00-scope-of-work.md`.

Bulk outputs are gitignored; keep small representative samples committed
so the repo stays reviewable without needing a full pipeline re-run.

**Status (December 2026):** real recorded results exist for Phases 1–4,
H1 (baseline training, compression/quantization verdict tables, H1's
confounded and controlled paired-test results), and the on-device
Jetson Orin Nano measurements for H2 (latency) and H3 (energy and power).
The Phase 1–4 and H1 numbers still live in `praxis_writeup.docx` and
`math_foundations_phases1-4_h1.docx`; extracting them into committed
CSV/Markdown tables and figures here is a known, outstanding gap, not
evidence the results don't exist. The H2 and H3 raw results are committed
under `tables/` as described next.

## tables/h2_results — latency (H2)

Single-window (batch 1) inference latency of the seven ONNX models on the
Jetson Orin Nano 8GB Super (25 W power mode, clocks locked at maximum),
measured one model at a time through ONNX Runtime with the TensorRT and
CUDA execution providers, with TF32 allowed and not allowed. Run on
23 November 2026 (Jetson clock).

- `h2_latency_summary.csv` — one row per model/provider/TF32 setting:
  timing statistics (min, median, p95, p99, mean, confidence interval).
- `h2_latency_paired.csv` — each model against the baseline with the same
  provider and TF32 setting, with percent change, its 95% confidence
  interval, and whether the pre-stated 25% reduction criterion is met.
- `h2_latency_raw.csv` — every individual timing (about 22,000 rows).
- `h2_latency_state.txt` — power mode, clocks and temperatures before and
  after the run.
- `h2_latency_stderr.log` — warnings printed during the run (TensorRT
  TF32-override notices; ONNX Runtime memory-copy notices on CUDA). No
  errors.

## tables/h3_results — energy and power (H3)

Energy per inference and average power of each model against the FP32
baseline, from tegrastats readings of the board's input power rail
(INA3221 VDD_IN) at 100 ms, with a 60 s idle measurement subtracted for
the net-energy figure. 20 s blocks, 5 repeats, 22 model/setting pairs.
H3 is met only if the 95% confidence interval lies beyond the threshold
(at least 20% less energy per inference or at least 3% less power).

- `h3_energy2_*` — **run 2, the run reported in the praxis** (Jetson
  clock 14 December 2026, 19:29–20:12). Verdict: H3 not supported.
- `h3_energy_*` — run 1 (14 December 2026, 00:01–00:45, a different clock
  state). Kept to show the experimentation; its readings from the
  separate wall-socket meter were not recorded validly, and it is not
  used for the verdict. Its energy and power results agree in sign with
  run 2.

Each run has the same seven files:

- `*_summary.csv` — per model/setting: mean power, total energy and net
  energy per inference, with confidence intervals.
- `*_paired.csv` — each model against the baseline (same provider and
  TF32 setting): percent change in net energy, total energy and power,
  with 95% confidence intervals and the two threshold checks.
- `*_blocks.csv` — one row per 20 s measurement block (110 rows).
- `*_power_trace.csv` — the full 100 ms tegrastats power log for the run.
- `*_manual.csv` — the wall-socket (Kill-A-Watt) readings and their ratio
  to the on-board sensor.
- `*_state.txt`, `*_stderr.log` — power mode and temperatures before and
  after the run; warnings printed during the run.

The H3 files were produced by `scripts/h3_energy.py`. Not committed: the
H2 latency script, the early H3 trial runs, and the ONNX parity and
INT8/TensorRT test outputs.
