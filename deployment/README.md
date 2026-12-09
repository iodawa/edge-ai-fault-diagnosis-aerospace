# Deployment

**Status (November 2026): not started.** This folder currently contains
planning/config scaffolding only — no ONNX export, TensorRT build, or
on-device Jetson Nano run has happened yet (Phase 6 of
[`docs/praxis/06-methodology-graphical-model.md`](../docs/praxis/06-methodology-graphical-model.md)).
Phases 1–4 and H1 (data, training, compression, quantization, and the
noise-robustness comparison) are done and confirmed on workstation/Colab
CPU — see [`README.md`](../README.md#current-status-as-of-november-2026)
— but nothing in this folder has been executed against real Jetson
hardware yet.

- `Dockerfile` / `docker-compose.yml` — containerize the inference server
  for JetPack (per the committee Q&A: "containerized via Docker on
  JetPack and triggered automatically from the onboard sensor bus").
- `jetson/tegrastats_logger.py` — wraps `tegrastats`/`jtop` to log
  per-inference power draw (INA3221) into `results/tables/jetson_bench/`.

JetPack + TensorRT are installed on the Jetson Nano itself, not via
`environment.yml` — follow NVIDIA's JetPack SDK install instructions for
the Jetson Nano before running anything in this folder.
