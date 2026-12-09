# Results

- `figures/` — generated plots (accuracy/latency/energy comparisons,
  noise-robustness curves).
- `tables/` — generated CSV/Markdown tables, including
  `tables/jetson_bench/` (raw on-device benchmark logs).
- `reports/` — the performance report and power/energy comparison
  deliverables named in `docs/praxis/00-scope-of-work.md`.

Bulk outputs are gitignored; keep small representative samples committed
so the repo stays reviewable without needing a full pipeline re-run.

**Status (November 2026):** real recorded results exist for Phases 1–4
and H1 (baseline training, compression/quantization verdict tables, H1's
confounded and controlled paired-test results), but they currently live
in `praxis_writeup.docx` and `math_foundations_phases1-4_h1.docx` — only
one figure (`figures/fig_hw_setup_diagram.png`) and empty `.gitkeep`
placeholders are committed under this folder so far. Extracting those
real numbers into committed CSV/Markdown tables and figures here is a
known, outstanding gap, not evidence the results don't exist. `tables/
jetson_bench/` has no data yet since Phase 6 (on-device benchmarking)
has not started.
