#!/usr/bin/env python3
"""h3_energy.py - Jetson Step 9, H3: energy and power per inference (INA3221 log + Kill-A-Watt P4400 cross-check).

STATUS (updated 2026-12-15): written 2026-12-09 and tested against a simulated Jetson (--simulate), then run on
the Jetson Orin Nano 8GB Super on 13-14 December 2026: three short trial runs (h3_try, h3_try2, h3_try3), then two
full runs. Run 1 (h3_energy_*) and run 2 (h3_energy2_*) are in results/tables/h3_results/; run 2 is the run
reported in the praxis. Only this header comment was changed on 2026-12-15; the code below it was not.
Notes from the runs: the Kill-A-Watt kWh display could not be used (its resolution is too coarse for a session
this short; run 2 shows a single 10 Wh step); the run 1 idle and full-load entries were invalid (read from the
kWh display), so the run 2 WATT readings at idle and full load are the plausibility check. The board's VDD_IN value updates about once a second although tegrastats prints
every 100 ms, so each 20 s block rests on only a few distinct readings (about 4 on average).

Method (execution plan, Section 5.2; committee log: Ron et al. 2022 approach)
  * Continuous log: `tegrastats --interval 100` (10 Hz). The module power rail (default VDD_IN, in mW) is the
    INA3221 reading. Every rail tegrastats prints is saved to <out>_power_trace.csv.
  * Idle baseline: the board sits idle for --idle-seconds (60); mean rail power over that window = P_idle.
  * Active blocks: for each model, one block = --seconds of back-to-back single-window inferences (batch 1,
    preprocessing + session.run(), same as h2_latency.py), cycling through the same 200 fixed-seed windows.
    One inference lasts about 0.3 ms, far shorter than the 100 ms sample, so energy per inference cannot be
    read from one inference: it is (mean power over the block) x (block length) / (number of inferences).
      energy_total_mJ = P_mean * T / n * 1000          (everything the rail draws while the loop runs)
      energy_net_mJ   = (P_mean - P_idle) * T / n * 1000   (idle subtracted, as the plan says)
    The first and last --margin seconds of every block are excluded from P_mean.
  * Blocks are repeated --repeats times with the models interleaved inside each repeat (slow drift hits all
    models alike). Each model is paired with the FP32 baseline by repeat number; percent change with a 95% CI.
  * Kill-A-Watt P4400 (no digital output): you are prompted three times, as in Section 5.2:
      1 idle: read the WATT display after the idle window;   2 full load: read WATT ~60 s into a baseline loop;
      3 session: read the kWh display at the start and at the end of the whole run.
    These are compared with the INA3221 log and printed. The meter measures AC power at the wall, including the
    power adapter's losses, so it should read HIGHER than the board rail. It is a plausibility check, not an
    equality test. The kWh display normally resolves 0.01 kWh (10 Wh): if the whole session uses less than about
    20 Wh, the kWh difference cannot be interpreted (the script says so).
  * Same providers/TF32 settings and fresh process per (provider, TF32) as h2_latency.py. TensorRT runs the four
    FP32 models; the QAT models run on CUDA only.

Before a real run (same conditions as the H2 run)
    sudo nvpmodel -q                 # 25 W mode
    sudo jetson_clocks               # lock clocks
    Close everything else on the board; do not touch the keyboard or SSH session during blocks if you can avoid it.
    Plug the Jetson's DC adapter into the Kill-A-Watt and reset/zero the kWh counter if the meter allows it.
    tegrastats may need sudo on your JetPack: if so, run this script with --tegrastats-cmd "sudo -n tegrastats --interval 100"
    after `sudo -v`, or run the whole script with sudo -E.

Quick tests (run these first)
    python ~/h3_energy.py --simulate --models baseline,recovered60 --repeats 3 --seconds 3 --idle-seconds 5 --load-seconds 8 --margin 0.5 --out /tmp/h3_sim_summary.csv
    cd ~ && python ~/h3_energy.py --models baseline --providers trt --tf32 on --repeats 1 --seconds 10 --idle-seconds 15 --load-seconds 20 --no-manual --out ~/h3_try_summary.csv
Full run
    cd ~ && python ~/h3_energy.py
    (22 configurations x 5 blocks x 20 s plus idle and load phases: about 45 minutes, TensorRT engine builds included)
Outputs: ~/h3_energy_summary.csv, _blocks.csv, _paired.csv, _power_trace.csv, _manual.csv, _state.txt, _stderr.log
Not done here: sensor read, window assembly, accuracy, and anything on the Kill-A-Watt that is not manual.
"""
import argparse
import csv
import datetime
import glob
import json
import math
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np

MODEL_ORDER = ["baseline", "recovered20", "recovered40", "recovered60", "qat20", "qat40", "qat60"]
TRT_MODELS = ["baseline", "recovered20", "recovered40", "recovered60"]
WARMUP = 10
SEED = 12345
N_WINDOWS = 200
RAIL_RE = re.compile(r"\b([A-Z][A-Z0-9_]+) (\d+)mW(?:/(\d+)mW)?")
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def tcrit(df):
    return T975.get(df, 1.96 + 2.5 / max(df + 1, 1))


# --------------------------------------------------------------------------- power log
class PowerLogger(threading.Thread):
    """Reads tegrastats lines (or simulated ones) and stores (host time, {rail: mW})."""

    def __init__(self, cmd, simulate_state=None):
        super().__init__(daemon=True)
        self.cmd, self.sim, self.samples, self.stop_flag = cmd, simulate_state, [], threading.Event()
        self.proc, self.error = None, None

    def add_line(self, line):
        rails = {m.group(1): int(m.group(2)) for m in RAIL_RE.finditer(line)}
        if rails:
            self.samples.append((time.time(), rails))

    def run(self):
        if self.sim is not None:
            rng = np.random.default_rng(7)
            while not self.stop_flag.is_set():
                p = self.sim["active_w"] if self.sim["active"] else self.sim["idle_w"]
                mw = int(round(p * 1000 + rng.normal(0, 60)))
                self.add_line("RAM 2000/7000MB CPU [3%%@1728] VDD_IN %dmW/%dmW VDD_CPU_GPU_CV 700mW/700mW VDD_SOC 1100mW/1100mW" % (mw, mw))
                time.sleep(0.1)
            return
        try:
            self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
            for line in self.proc.stdout:
                self.add_line(line)
                if self.stop_flag.is_set():
                    break
        except Exception as e:
            self.error = "%s: %s" % (type(e).__name__, e)

    def stop(self):
        self.stop_flag.set()
        if self.proc:
            self.proc.terminate()

    def window_mean_w(self, rail, t0, t1):
        v = [r[rail] for t, r in self.samples if t0 <= t <= t1 and rail in r]
        return (float(np.mean(v)) / 1000.0, len(v)) if v else (float("nan"), 0)

    def energy_j(self, rail, t0, t1):
        """Riemann sum of rail power over [t0, t1] (the Section 9 formula)."""
        pts = [(t, r[rail]) for t, r in self.samples if t0 <= t <= t1 and rail in r]
        if len(pts) < 2:
            return float("nan")
        return sum(pts[i][1] / 1000.0 * (pts[i + 1][0] - pts[i][0]) for i in range(len(pts) - 1))


# --------------------------------------------------------------------------- inference loops (child, or in-process when simulating)
def make_providers(kind):
    if kind == "trt":
        opts = {"trt_fp16_enable": False, "trt_int8_enable": False,
                "trt_profile_min_shapes": "window:1x28x50", "trt_profile_opt_shapes": "window:1x28x50",
                "trt_profile_max_shapes": "window:1x28x50"}
        return [("TensorrtExecutionProvider", opts), "CUDAExecutionProvider", "CPUExecutionProvider"], "TensorrtExecutionProvider"
    if kind == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], "CUDAExecutionProvider"
    return ["CPUExecutionProvider"], "CPUExecutionProvider"


def block_loop(run_once, windows, seconds, emit, model, rep, sim=None, active_w=None):
    """Back-to-back inferences for `seconds`; emits start/end wall times and the inference count."""
    n, k, nw = 0, 0, len(windows)
    if sim is not None:
        sim["active"], sim["active_w"] = True, active_w
    t_start = time.time()
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        for _ in range(50):                      # check the clock every 50 inferences, not every one
            run_once(windows[k % nw]); k += 1; n += 1
    t_end = time.time()
    if sim is not None:
        sim["active"] = False
    emit({"type": "block", "model": model, "rep": rep, "t_start": t_start, "t_end": t_end, "n": n})


def run_child(a, sim=None):
    """One (provider, TF32) setting. Prints EVENT lines (JSON) on stdout."""
    def emit(d):
        print("EVENT " + json.dumps(d), flush=True)
    names = [m for m in a.models.split(",") if m]
    if sim is not None:                          # simulated Jetson: stub sessions with known power and speed
        rs = np.random.default_rng(1)
        windows = [rs.normal(size=(1, 28, 50)).astype(np.float32) for _ in range(N_WINDOWS)]
        spec = {"baseline": (0.00040, 8.0), "recovered20": (0.00036, 7.95), "recovered40": (0.00033, 7.9), "recovered60": (0.00030, 7.85)}
        sessions = {}
        for m in names:
            sleep_s, watts = spec.get(m, (0.0004, 8.0))
            sessions[m] = ((lambda s: (lambda x: time.sleep(s)))(sleep_s), watts)
    else:
        import onnxruntime as ort
        X = np.load(os.path.join(a.data_dir, "val_X.npy"), mmap_mode="r")
        idx = np.random.default_rng(SEED).choice(len(X), size=WARMUP + N_WINDOWS, replace=False)   # same windows as h2_latency.py
        rs = np.random.default_rng(SEED + 1)
        mean = rs.normal(0.0, 1.0, (28, 1)).astype(np.float32)
        std = rs.uniform(0.5, 2.0, (28, 1)).astype(np.float32)
        raw = lambda i: np.ascontiguousarray(X[i], dtype=np.float32) * std + mean
        windows = [raw(i) for i in idx[WARMUP:]]
        warm = [raw(i) for i in idx[:WARMUP]]
        providers, wanted = make_providers(a.provider)
        sessions = {}
        for m in names:
            try:
                sess = ort.InferenceSession(os.path.join(a.models_dir, m + ".onnx"), providers=providers)
                if wanted not in sess.get_providers():
                    emit({"type": "error", "model": m, "msg": "requested provider NOT active: " + str(sess.get_providers())}); continue
                prep = lambda w: np.ascontiguousarray(((w - mean) / std)[None, :, :], dtype=np.float32)
                run = (lambda s, p: (lambda w: s.run(["logits"], {"window": p(w)})))(sess, prep)
                for w in warm:
                    run(w)                       # warm-ups, discarded (TensorRT builds its engine on the first call)
                sessions[m] = (run, None)
            except Exception as e:
                emit({"type": "error", "model": m, "msg": (type(e).__name__ + ": " + str(e)).replace("\n", " ")[:300]})
    emit({"type": "ready", "t": time.time(), "models": list(sessions)})
    for rep in range(a.repeats):
        for m, (run, watts) in sessions.items():
            emit({"type": "start", "model": m, "rep": rep, "t": time.time()})
            block_loop(run, windows, a.seconds, emit, m, rep, sim=sim, active_w=watts)


# --------------------------------------------------------------------------- parent helpers
def state_snapshot(label):
    lines = ["===== %s  %s =====" % (label, datetime.datetime.now().isoformat(timespec="seconds"))]
    for cmd in (["nvpmodel", "-q"], ["sudo", "-n", "jetson_clocks", "--show"], ["jetson_clocks", "--show"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            if r.returncode == 0 and r.stdout.strip():
                lines += ["$ " + " ".join(cmd), r.stdout.strip()]
                if "jetson_clocks" in cmd:
                    break
        except Exception as e:
            lines.append("$ %s -> %s" % (" ".join(cmd), type(e).__name__))
    temps = []
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            temps.append("%s=%.1fC" % (open(z + "/type").read().strip(), int(open(z + "/temp").read()) / 1000.0))
        except Exception:
            pass
    lines.append("thermal zones: " + (", ".join(temps) if temps else "unavailable"))
    return "\n".join(lines) + "\n"


def ask(prompt, a, sim_value):
    """Manual Kill-A-Watt reading. Returns (float or None, host time of the prompt)."""
    t = time.time()
    if a.no_manual or a.simulate:
        return (sim_value if a.simulate else None), t
    sys.stdout.write("\a")
    while True:
        s = input("\n>>> " + prompt + " (number, or Enter to skip): ").strip()
        if s == "":
            return None, t
        try:
            return float(s), t
        except ValueError:
            print("    not a number, try again")


def run_child_proc(a, provider, tf32, models, repeats, seconds, errlog, on_ready=None):
    env = os.environ.copy(); env.pop("NVIDIA_TF32_OVERRIDE", None)
    if tf32 == "off":
        env["NVIDIA_TF32_OVERRIDE"] = "0"
    cmd = [sys.executable, os.path.abspath(__file__), "--child", "--provider", provider, "--models", ",".join(models),
           "--data-dir", a.data_dir, "--models-dir", a.models_dir, "--repeats", str(repeats), "--seconds", str(seconds)]
    events = []
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=errlog, text=True)
    first_start = threading.Event()

    def reader():
        for line in p.stdout:
            if line.startswith("EVENT "):
                d = json.loads(line[6:]); events.append(d)
                if d["type"] == "start":
                    first_start.set()
    th = threading.Thread(target=reader, daemon=True); th.start()
    if on_ready:
        first_start.wait(timeout=600)
        on_ready()
    p.wait(); th.join()
    return events, p.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=os.path.expanduser("~/jetson_parity"))
    ap.add_argument("--models-dir", default=os.path.expanduser("~/onnx"))
    ap.add_argument("--models", default="")
    ap.add_argument("--providers", default="trt,cuda")
    ap.add_argument("--tf32", default="on,off")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=20.0, help="length of one block")
    ap.add_argument("--idle-seconds", type=float, default=60.0)
    ap.add_argument("--load-seconds", type=float, default=90.0, help="baseline loop used for the full-load Kill-A-Watt reading")
    ap.add_argument("--margin", type=float, default=2.0, help="seconds trimmed from each end of a block")
    ap.add_argument("--rail", default="VDD_IN", help="tegrastats rail used for power (module input)")
    ap.add_argument("--tegrastats-cmd", default="tegrastats --interval 100")
    ap.add_argument("--no-manual", action="store_true", help="skip the Kill-A-Watt prompts")
    ap.add_argument("--simulate", action="store_true", help="test mode: simulated tegrastats and stub models (no Jetson needed)")
    ap.add_argument("--out", default=os.path.expanduser("~/h3_energy_summary.csv"))
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--provider", default="cuda", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        run_child(a); return

    chosen = [m for m in a.models.split(",") if m] or MODEL_ORDER
    base = os.path.splitext(a.out)[0]
    base = base[:-8] if base.endswith("_summary") else base
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sim = {"active": False, "idle_w": 5.0, "active_w": 8.0} if a.simulate else None
    log = PowerLogger(a.tegrastats_cmd.split(), sim)
    state_f = base + "_state.txt"
    open(state_f, "w").write(state_snapshot("BEFORE the run"))
    log.start(); time.sleep(1.5)
    if log.error or not log.samples:
        sys.exit("tegrastats produced no data (%s). Try --tegrastats-cmd \"sudo -n tegrastats --interval 100\" after `sudo -v`." % (log.error or "no output"))
    seen = sorted(log.samples[-1][1])
    if a.rail not in seen:
        sys.exit("rail %s not in tegrastats output. Rails seen: %s. Use --rail <name>." % (a.rail, ", ".join(seen)))
    print("power log running; rails: %s; using %s" % (", ".join(seen), a.rail))
    manual = []                                           # (point, kind, value, host_time)

    kwh0, t_kwh0 = ask("Read the Kill-A-Watt kWh display NOW (session start)", a, 12.340)
    manual.append(("3a session start", "kWh", kwh0, t_kwh0))
    print("\nIdle phase: leave the board idle for %.0f s ..." % a.idle_seconds)
    t_idle0 = time.time(); time.sleep(a.idle_seconds); t_idle1 = time.time()
    watts_idle, t_p = ask("Read the Kill-A-Watt WATT display NOW (board idle)", a, 5.6)
    manual.append(("1 idle", "W", watts_idle, t_p))
    p_idle, n_idle = log.window_mean_w(a.rail, t_idle0 + a.margin, t_idle1)
    print("  INA3221 idle mean: %.3f W (%d samples)" % (p_idle, n_idle))

    errlog = open(base + "_stderr.log", "w")
    configs = []
    for p in [x.strip() for x in a.providers.split(",") if x.strip()]:
        for t in ([x.strip() for x in a.tf32.split(",") if x.strip()]):
            ms = [m for m in chosen if (p != "trt" or m in TRT_MODELS)]
            if ms:
                configs.append((p, t, ms))

    def run_events(provider, tf32, models, repeats, seconds, on_ready=None):
        if a.simulate:
            ev = []
            run_args = argparse.Namespace(models=",".join(models), repeats=repeats, seconds=seconds, provider=provider)
            import io, contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                th = threading.Thread(target=run_child, args=(run_args, sim)); th.start()
                if on_ready:
                    time.sleep(0.5); on_ready()
                th.join()
            return [json.loads(l[6:]) for l in buf.getvalue().splitlines() if l.startswith("EVENT ")], 0
        return run_child_proc(a, provider, tf32, models, repeats, seconds, errlog, on_ready)

    # full-load Kill-A-Watt reading: first config, baseline only, one long block
    p0, t0_, _ = configs[0]
    print("\nFull-load phase (%s, TF32 %s, baseline): a long baseline loop runs; you will be prompted about 60 s in." % (p0, t0_))
    holder = {}

    def load_prompt():
        wait = min(60.0, a.load_seconds * 0.7)
        time.sleep(wait)
        holder["v"], holder["t"] = ask("Read the Kill-A-Watt WATT display NOW (full load)", a, 8.9)
    ev, rc = run_events(p0, t0_, ["baseline"], 1, a.load_seconds, on_ready=load_prompt)
    manual.append(("2 full load", "W", holder.get("v"), holder.get("t", time.time())))

    # main measurement
    blocks = []
    for p, t, ms in configs:
        print("running: provider=%s TF32=%s models=%s ..." % (p, t, ",".join(ms)), flush=True)
        ev, rc = run_events(p, t, ms, a.repeats, a.seconds)
        for e in ev:
            if e["type"] == "error":
                print("  ERROR", e["model"], e["msg"])
            elif e["type"] == "block":
                pm, ns = log.window_mean_w(a.rail, e["t_start"] + a.margin, e["t_end"] - a.margin)
                dur = e["t_end"] - e["t_start"]
                blocks.append(dict(provider=p, tf32=t, model=e["model"], rep=e["rep"], t_start=round(e["t_start"], 3),
                                   t_end=round(e["t_end"], 3), duration_s=round(dur, 4), n_inferences=e["n"], samples=ns,
                                   p_mean_w=pm, p_idle_w=p_idle,
                                   energy_total_mj=pm * dur / e["n"] * 1000.0, energy_net_mj=(pm - p_idle) * dur / e["n"] * 1000.0))
        if rc:
            print("  WARNING: child exited with code", rc, "- see", errlog.name)
    kwh1, t_kwh1 = ask("Read the Kill-A-Watt kWh display NOW (session end)", a, 12.341)
    manual.append(("3b session end", "kWh", kwh1, t_kwh1))
    t_end = time.time(); log.stop(); errlog.close()
    open(state_f, "a").write("\n" + state_snapshot("AFTER the run"))

    # ---- write outputs
    BF = ["provider", "tf32", "model", "rep", "t_start", "t_end", "duration_s", "n_inferences", "samples", "p_mean_w", "p_idle_w", "energy_total_mj", "energy_net_mj"]
    with open(base + "_blocks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BF); w.writeheader(); w.writerows(blocks)
    rails = sorted({k for _, r in log.samples for k in r})
    with open(base + "_power_trace.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["host_time_s"] + rails)
        for t, r in log.samples:
            w.writerow([round(t, 3)] + [r.get(k, "") for k in rails])

    def stats(vals):
        v = np.array(vals, float); n = len(v)
        sd = float(v.std(ddof=1)) if n > 1 else float("nan")
        return float(v.mean()), sd, (tcrit(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")), n
    groups = {}
    for b in blocks:
        groups.setdefault((b["provider"], b["tf32"], b["model"]), []).append(b)
    summary = []
    for (p, t, m), bs in groups.items():
        row = dict(provider=p, tf32=t, model=m, blocks=len(bs), samples_per_block=int(np.mean([b["samples"] for b in bs])),
                   rate_hz=round(float(np.mean([b["samples"] / max(b["duration_s"] - 2 * a.margin, 1e-9) for b in bs])), 2))
        for key in ("p_mean_w", "energy_total_mj", "energy_net_mj"):
            mu, sd, ci, n = stats([b[key] for b in bs])
            row.update({key + "_mean": mu, key + "_sd": sd, key + "_ci95": ci})
        summary.append(row)
    SF = list(summary[0].keys()) if summary else []
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SF); w.writeheader(); w.writerows(summary)
    paired = []
    for (p, t, m), bs in groups.items():
        ref = groups.get((p, t, "baseline"))
        if m == "baseline" or not ref:
            continue
        byrep = {b["rep"]: b for b in ref}
        common = [b for b in bs if b["rep"] in byrep]
        if len(common) < 3:
            continue
        row = dict(provider=p, tf32=t, model=m, reference="baseline, same provider", n_pairs=len(common))
        for key, label in (("energy_net_mj", "energy_net"), ("energy_total_mj", "energy_total"), ("p_mean_w", "power")):
            d = np.array([b[key] - byrep[b["rep"]][key] for b in common]); r = float(np.mean([byrep[b["rep"]][key] for b in common]))
            md, sd = float(d.mean()), float(d.std(ddof=1)); half = tcrit(len(d) - 1) * sd / math.sqrt(len(d))
            row[label + "_pct"], row[label + "_pct_lo"], row[label + "_pct_hi"] = 100 * md / r, 100 * (md - half) / r, 100 * (md + half) / r
        row["energy_net_ge20_ci"] = bool(row["energy_net_pct_hi"] <= -20.0)
        row["power_ge3_ci"] = bool(row["power_pct_hi"] <= -3.0)
        paired.append(row)
    if paired:
        with open(base + "_paired.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(paired[0].keys())); w.writeheader(); w.writerows(paired)

    # ---- Kill-A-Watt comparison
    comp = []
    for point, kind, v, tt in manual:
        if point == "1 idle":
            comp.append((point, v, p_idle, "W"))
        elif point == "2 full load" and v is not None:
            pm, _ = log.window_mean_w(a.rail, tt - 10, tt + 3)   # the seconds around the moment the meter was read
            comp.append((point, v, pm, "W"))
    k0, k1 = manual[0][2], manual[-1][2]
    ina_wh = log.energy_j(a.rail, manual[0][3], manual[-1][3]) / 3600.0   # joules -> Wh
    with open(base + "_manual.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["point", "kill_a_watt", "ina3221", "unit", "ratio_kaw_over_ina"])
        for point, v, ina, unit in comp:
            w.writerow([point, v, "%.3f" % ina, unit, "" if v is None else "%.3f" % (v / ina)])
        if k0 is not None and k1 is not None:
            w.writerow(["3 session energy", "%.1f" % ((k1 - k0) * 1000), "%.1f" % ina_wh, "Wh", "" if ina_wh <= 0 else "%.3f" % ((k1 - k0) * 1000 / ina_wh)])

    # ---- console report
    print("\nIdle power (INA3221, %s): %.3f W" % (a.rail, p_idle))
    print("%-5s %-4s %-12s %9s %12s %12s %9s" % ("prov", "tf32", "model", "P W", "E total mJ", "E net mJ", "samples"))
    for r in summary:
        print("%-5s %-4s %-12s %9.3f %12.5f %12.5f %9d" % (r["provider"], r["tf32"], r["model"], r["p_mean_w_mean"], r["energy_total_mj_mean"], r["energy_net_mj_mean"], r["samples_per_block"]))
        if r["rate_hz"] < 8:
            print("      WARNING: effective sampling rate %.1f Hz is below the planned 10 Hz" % r["rate_hz"])
    print("\nPaired change against the baseline (negative = less):")
    for r in paired:
        print("%-5s %-4s %-12s net energy %6.1f%% [%6.1f%%, %6.1f%%]  power %6.1f%% [%6.1f%%, %6.1f%%]  >=20%% energy (CI): %s  >=3%% power (CI): %s" % (
            r["provider"], r["tf32"], r["model"], r["energy_net_pct"], r["energy_net_pct_lo"], r["energy_net_pct_hi"],
            r["power_pct"], r["power_pct_lo"], r["power_pct_hi"], r["energy_net_ge20_ci"], r["power_ge3_ci"]))
    print("\nKill-A-Watt vs INA3221 (the meter measures AC at the wall, so it should read higher than the board rail):")
    for point, v, ina, unit in comp:
        print("  %-16s meter %s  INA3221 %.3f %s" % (point, "skipped" if v is None else "%.3f" % v, ina, unit))
    if k0 is not None and k1 is not None:
        d_wh = (k1 - k0) * 1000
        print("  3 session energy  meter %.1f Wh  INA3221 %.1f Wh over %.0f s" % (d_wh, ina_wh, t_end - manual[0][3]))
        if ina_wh < 20:
            print("  NOTE: under ~20 Wh the kWh display (usually 0.01 kWh steps) cannot resolve this comparison; treat point 3 as not interpretable.")
    print("\nWritten:", a.out, base + "_blocks.csv", base + "_paired.csv", base + "_power_trace.csv", base + "_manual.csv", state_f)
    print("Check", state_f, "for clock or temperature changes between BEFORE and AFTER.")


if __name__ == "__main__":
    main()
