#!/usr/bin/env python3
"""Multi-process Python driver launching persistent single-threaded Julia workers
(zero shared-GC contention) for the Third-Order Diagnostic Sweep on the frozen canonical engine.

Panels (all paired across identical BASE_SEED=20260425 markets, N=1,000, 60 rounds):
  1. strategic_diffusion (5 cells, balanced 250x4, REAL_NF, depth=2, focal-I/K pivot ON):
       DIFF_25_FRONTIER_ONLY_SELF   [anchor == REAL_NF_DIAG_C3_FRONTIER_ONLY]
       DIFF_25_FRONTIER_ONLY_CROSS  (25%, Frontier only, cross-tier)
       DIFF_50_FRONTIER_ADV         (50%, Frontier + Advanced, cross-tier)
       DIFF_75_ALL_AI               (75%, all 3 AI tiers, cross-tier)
       DIFF_100_ALL_TIERS           [anchor == REAL_NF_C8]
  2A. frontier_share_reactive (6 cells, canonical reactive BASELINE, f in {2,5,10,15,25,50}%):
       SHARE_REACT_F02 .. SHARE_REACT_F50  [F25 anchor == BASE_SB_C0]
  2B. frontier_share_strategic (6 cells, primary symmetric REAL_NF_C8FH, f in {2,5,10,15,25,50}%):
       SHARE_STRAT_F02 .. SHARE_STRAT_F50  [F25 anchor == REAL_NF_C8FH]

Usage (from the Julia package root):
  SWEEP_N_RUNS=30 SWEEP_WORKERS=8 python3 scripts/run_third_order_share_sweep.py

If ARC_SA_PER_RUN points to an existing strategic_anticipation_per_run.csv, the 4 balanced (25%)
anchor cells verify seed 1 live (<= 1e-12) and reuse seeds 1..N_RUNS; otherwise all 17 cells run live.
"""
from __future__ import annotations

import csv
import json
import math
import os
import queue
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
JULIA_DIR = SCRIPT_DIR.parent
WORKER_JL = SCRIPT_DIR / "third_order_worker.jl"
DEFAULT_ARC_SA = JULIA_DIR / "results" / "strategic_anticipation_flux_r3_flux_r3_20261213_v2" / "strategic_anticipation_per_run.csv"
BASE_SEED = int(os.environ.get("BASE_SEED", "20260425"))
REAL_OPS_MULT = 1.85  # 0.85 * 1.85 = 1.5725

ANCHOR_MAP = {
    "DIFF_25_FRONTIER_ONLY_SELF": "REAL_NF_DIAG_C3_FRONTIER_ONLY",
    "DIFF_100_ALL_TIERS": "REAL_NF_C8",
    "SHARE_REACT_F25": "BASE_SB_C0",
    "SHARE_STRAT_F25": "REAL_NF_C8FH",
}


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < 1e-30:
            d = 1e-30
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < 1e-30:
            d = 1e-30
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_t_summary(vals: np.ndarray) -> tuple[float, float, float, float]:
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 1.0
    mean = float(np.mean(vals))
    if n < 2:
        return mean, mean, mean, 1.0
    sd = float(np.std(vals, ddof=1))
    if sd == 0.0:
        return mean, mean, mean, 1.0 if mean == 0.0 else 0.0
    se = sd / math.sqrt(n)
    t_stat = abs(mean / se)
    df = n - 1
    p = _betainc(0.5 * df, 0.5, df / (df + t_stat * t_stat))
    lo_t, hi_t = 1.9, 13.0
    for _ in range(60):
        mid = 0.5 * (lo_t + hi_t)
        if _betainc(0.5 * df, 0.5, df / (df + mid * mid)) > 0.05:
            lo_t = mid
        else:
            hi_t = mid
    t_crit = 0.5 * (lo_t + hi_t)
    return mean, mean - t_crit * se, mean + t_crit * se, p


def build_specs() -> list[dict]:
    specs: list[dict] = []
    # Panel 1: Strategic-Foresight Diffusion Ladder (balanced 250x4, REAL_NF, depth=2, pivot=true)
    specs.append(dict(panel="strategic_diffusion", condition="DIFF_25_FRONTIER_ONLY_SELF", param_value=0.25, frontier_share=0.25, ops_mult=REAL_OPS_MULT, follow=False, pivot=True, ts_enabled=True, depth=2, ts_tiers=["premium"], cross=False, full=False, ch=False))
    specs.append(dict(panel="strategic_diffusion", condition="DIFF_25_FRONTIER_ONLY_CROSS", param_value=0.25, frontier_share=0.25, ops_mult=REAL_OPS_MULT, follow=False, pivot=True, ts_enabled=True, depth=2, ts_tiers=["premium"], cross=True, full=False, ch=False))
    specs.append(dict(panel="strategic_diffusion", condition="DIFF_50_FRONTIER_ADV", param_value=0.50, frontier_share=0.25, ops_mult=REAL_OPS_MULT, follow=False, pivot=True, ts_enabled=True, depth=2, ts_tiers=["premium", "advanced"], cross=True, full=False, ch=False))
    specs.append(dict(panel="strategic_diffusion", condition="DIFF_75_ALL_AI", param_value=0.75, frontier_share=0.25, ops_mult=REAL_OPS_MULT, follow=False, pivot=True, ts_enabled=True, depth=2, ts_tiers=["premium", "advanced", "basic"], cross=True, full=False, ch=False))
    specs.append(dict(panel="strategic_diffusion", condition="DIFF_100_ALL_TIERS", param_value=1.00, frontier_share=0.25, ops_mult=REAL_OPS_MULT, follow=False, pivot=True, ts_enabled=True, depth=2, ts_tiers=["premium", "advanced", "basic", "none"], cross=True, full=False, ch=False))

    # Panel 2A: Frontier Population-Share Sweep under Canonical Reactive Baseline (BASELINE)
    for f in (0.02, 0.05, 0.10, 0.15, 0.25, 0.50):
        pct = int(round(100 * f))
        specs.append(dict(panel="frontier_share_reactive", condition=f"SHARE_REACT_F{pct:02d}", param_value=f, frontier_share=f, ops_mult=1.0, follow=True, pivot=False, ts_enabled=False, depth=0, ts_tiers=[], cross=False, full=False, ch=False))

    # Panel 2B: Frontier Population-Share Sweep under Primary Symmetric Strategic Benchmark (REAL_NF_C8FH)
    for f in (0.02, 0.05, 0.10, 0.15, 0.25, 0.50):
        pct = int(round(100 * f))
        specs.append(dict(panel="frontier_share_strategic", condition=f"SHARE_STRAT_F{pct:02d}", param_value=f, frontier_share=f, ops_mult=REAL_OPS_MULT, follow=False, pivot=True, ts_enabled=True, depth=1, ts_tiers=["premium", "advanced", "basic", "none"], cross=True, full=True, ch=True))

    return specs


def load_arc_anchor_rows(spec: dict, arc_cond: str, arc_df: pd.DataFrame, n_runs: int) -> list[dict]:
    sub = arc_df[(arc_df["condition"] == arc_cond) & (arc_df["run_idx"] <= n_runs)]
    rows: list[dict] = []
    for r in range(1, n_runs + 1):
        g = sub[sub["run_idx"] == r].set_index("tier")
        assert set(g.index) == {"none", "basic", "advanced", "premium"}, f"Missing tiers in {arc_cond} r={r}"
        seed = int(g.loc["premium", "seed"])
        assert seed == BASE_SEED + r, f"Seed mismatch in {arc_cond} r={r}: {seed}"
        pooled_surv = float(g["surv"].mean())
        rows.append({
            "panel": spec["panel"],
            "condition": spec["condition"],
            "param_value": float(spec["frontier_share"]),
            "param_display": float(spec["param_value"]),
            "run_idx": r,
            "seed": seed,
            "n_prem": 250,
            "pooled_surv": pooled_surv,
            "surv_none": float(g.loc["none", "surv"]),
            "surv_basic": float(g.loc["basic", "surv"]),
            "surv_adv": float(g.loc["advanced", "surv"]),
            "surv_prem": float(g.loc["premium", "surv"]),
            "nw_none": float(g.loc["none", "nw"]),
            "nw_adv": float(g.loc["advanced", "nw"]),
            "nw_prem": float(g.loc["premium", "nw"]),
            "vc_none": float(g.loc["none", "val_cap"]),
            "vc_adv": float(g.loc["advanced", "val_cap"]),
            "vc_prem": float(g.loc["premium", "val_cap"]),
            "sat_none": float(g.loc["none", "sat_mat"]),
            "sat_prem": float(g.loc["premium", "sat_mat"]),
            "cmult_none": float(g.loc["none", "cmult"]),
            "cmult_prem": float(g.loc["premium", "cmult"]),
            "top5_none": float(g.loc["none", "top5_conc"]),
            "top5_prem": float(g.loc["premium", "top5_conc"]),
        })
    return rows


def main() -> None:
    n_runs = int(os.environ.get("SWEEP_N_RUNS", "30"))
    n_workers = int(os.environ.get("SWEEP_WORKERS", str(max(1, min(os.cpu_count() or 4, 8)))))
    out_dir = Path(os.environ.get("SWEEP_OUT_DIR", str(JULIA_DIR / "results" / "third_order_share_sweep")))
    out_dir.mkdir(parents=True, exist_ok=True)

    arc_path_env = os.environ.get("ARC_SA_PER_RUN", str(DEFAULT_ARC_SA))
    arc_path = Path(arc_path_env) if arc_path_env else None
    arc_df = pd.read_csv(arc_path) if (arc_path is not None and arc_path.is_file()) else None

    specs = build_specs()
    reused_results: list[dict] = []
    anchor_r1_arc: dict[str, dict] = {}
    live_jobs: list[dict] = []

    for s in specs:
        cond = s["condition"]
        if arc_df is not None and cond in ANCHOR_MAP:
            arc_rows = load_arc_anchor_rows(s, ANCHOR_MAP[cond], arc_df, n_runs)
            reused_results.extend(arc_rows)
            anchor_r1_arc[cond] = arc_rows[0]
            j = dict(s)
            j["run_idx"] = 1
            j["seed"] = BASE_SEED + 1
            j["_verify_anchor"] = True
            live_jobs.append(j)
        else:
            for r in range(1, n_runs + 1):
                j = dict(s)
                j["run_idx"] = r
                j["seed"] = BASE_SEED + r
                j["_verify_anchor"] = False
                live_jobs.append(j)

    live_jobs.sort(key=lambda x: (0 if x["ts_enabled"] else 1, -x["frontier_share"], x["run_idx"]))

    n_live = len(live_jobs)
    mode_desc = f"{len(specs) - len(anchor_r1_arc)} live + {len(anchor_r1_arc)} ARC-verified anchors"
    print(
        f"Third-Order Multi-Process Sweep | cells={len(specs)} ({mode_desc}) "
        f"| seeds={n_runs} | live_runs={n_live} | workers={n_workers}",
        flush=True,
    )
    t0 = time.time()

    job_q: queue.Queue = queue.Queue()
    for j in live_jobs:
        job_q.put(j)

    live_results: list[dict] = []
    anchor_checks: dict[str, dict] = {}
    lock = threading.Lock()
    errors: list[str] = []

    def worker_fn(wid: int) -> None:
        wenv = dict(os.environ)
        wenv["OPENBLAS_NUM_THREADS"] = "1"
        wenv["OMP_NUM_THREADS"] = "1"
        wenv["MKL_NUM_THREADS"] = "1"
        proc = subprocess.Popen(
            [
                "julia", "-t", "1", "--gcthreads=1",
                "--heap-size-hint=1800M",
                "--project=.", str(WORKER_JL),
            ],
            cwd=str(JULIA_DIR),
            env=wenv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        ready_line = proc.stdout.readline()
        if not ready_line or "ready" not in ready_line:
            err = proc.stderr.read() if proc.stderr else ""
            with lock:
                errors.append(f"worker {wid} failed startup: {err[-1000:]}")
            proc.kill()
            return
        try:
            while True:
                try:
                    j = job_q.get_nowait()
                except queue.Empty:
                    break
                is_anchor = bool(j.pop("_verify_anchor", False))
                proc.stdin.write(json.dumps(j) + "\n")
                proc.stdin.flush()
                out_line = proc.stdout.readline()
                if not out_line:
                    err = proc.stderr.read() if proc.stderr else ""
                    with lock:
                        errors.append(f"worker {wid} EOF on {j['condition']} r={j['run_idx']}: {err[-1000:]}")
                    break
                res = json.loads(out_line)
                with lock:
                    if is_anchor:
                        anchor_checks[j["condition"]] = res
                    else:
                        live_results.append(res)
                    c = len(live_results) + len(anchor_checks)
                    if c % 25 == 0 or c == n_live or c == 1:
                        rate = c / max(time.time() - t0, 1e-6)
                        print(f"  progress: {c}/{n_live} ({time.time() - t0:.1f}s elapsed, {rate:.2f} runs/s)", flush=True)
        finally:
            try:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
            except Exception:
                pass
            proc.wait(timeout=15)

    threads = [threading.Thread(target=worker_fn, args=(w,)) for w in range(n_workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    if errors:
        raise RuntimeError("Worker errors:\n" + "\n".join(errors))

    max_anchor_surv_diff = 0.0
    max_anchor_vc_diff = 0.0
    for cond, live_r in anchor_checks.items():
        arc_r = anchor_r1_arc[cond]
        ds = max(abs(live_r["surv_prem"] - arc_r["surv_prem"]), abs(live_r["surv_none"] - arc_r["surv_none"]))
        dv = max(abs(live_r["vc_prem"] - arc_r["vc_prem"]), abs(live_r["vc_none"] - arc_r["vc_none"]))
        max_anchor_surv_diff = max(max_anchor_surv_diff, ds)
        max_anchor_vc_diff = max(max_anchor_vc_diff, dv)
        assert ds <= 1e-12 and dv <= 1e-12, f"Anchor mismatch on {cond}: ds={ds}, dv={dv}"
    if anchor_checks:
        print(f"Anchor verification PASS ({len(anchor_checks)}/{len(anchor_checks)}): max_surv_diff={max_anchor_surv_diff:.2e}, max_vc_diff={max_anchor_vc_diff:.2e}", flush=True)

    all_results = reused_results + live_results
    expected_rows = len(specs) * n_runs
    assert len(all_results) == expected_rows, f"Expected {expected_rows} rows, got {len(all_results)}"

    cond_order = {s["condition"]: idx for idx, s in enumerate(specs)}
    df = pd.DataFrame(all_results)
    df["_ord"] = df["condition"].map(cond_order)
    df = df.sort_values(["_ord", "run_idx"]).drop(columns=["_ord"])

    per_run_csv = out_dir / "third_order_share_sweep_per_run.csv"
    df.to_csv(per_run_csv, index=False)

    sum_rows = []
    for s in specs:
        panel, cond = s["panel"], s["condition"]
        g = df[(df["panel"] == panel) & (df["condition"] == cond)]
        surv_pn, surv_pn_lo, surv_pn_hi, surv_pn_p = paired_t_summary(100.0 * (g["surv_prem"].to_numpy() - g["surv_none"].to_numpy()))
        surv_pa, _, _, surv_pa_p = paired_t_summary(100.0 * (g["surv_prem"].to_numpy() - g["surv_adv"].to_numpy()))
        nw_pn, nw_pn_lo, nw_pn_hi, nw_pn_p = paired_t_summary((g["nw_prem"].to_numpy() - g["nw_none"].to_numpy()) / 1000.0)
        vc_pn, vc_pn_lo, vc_pn_hi, vc_pn_p = paired_t_summary(g["vc_prem"].to_numpy() - g["vc_none"].to_numpy())
        cmult_pn, _, _, _ = paired_t_summary(g["cmult_prem"].to_numpy() - g["cmult_none"].to_numpy())
        top5_pn, _, _, _ = paired_t_summary(100.0 * (g["top5_prem"].to_numpy() - g["top5_none"].to_numpy()))
        sum_rows.append({
            "panel": panel,
            "condition": cond,
            "source": f"ARC_82ac982:{ANCHOR_MAP[cond]}" if cond in anchor_r1_arc else "LOCAL_82ac982_LIVE",
            "param_value": float(g["param_display"].iloc[0]),
            "n_runs": len(g),
            "n_prem_per_market": int(g["n_prem"].iloc[0]),
            "pooled_surv_pct": 100.0 * float(g["pooled_surv"].mean()),
            "surv_none_pct": 100.0 * float(g["surv_none"].mean()),
            "surv_prem_pct": 100.0 * float(g["surv_prem"].mean()),
            "surv_pn_pp": surv_pn,
            "surv_pn_lo_pp": surv_pn_lo,
            "surv_pn_hi_pp": surv_pn_hi,
            "surv_pn_p": surv_pn_p,
            "surv_pa_pp": surv_pa,
            "surv_pa_p": surv_pa_p,
            "nw_pn_k": nw_pn,
            "nw_pn_lo_k": nw_pn_lo,
            "nw_pn_hi_k": nw_pn_hi,
            "nw_pn_p": nw_pn_p,
            "vc_pn": vc_pn,
            "vc_pn_lo": vc_pn_lo,
            "vc_pn_hi": vc_pn_hi,
            "vc_pn_p": vc_pn_p,
            "cmult_prem": float(g["cmult_prem"].mean()),
            "cmult_none": float(g["cmult_none"].mean()),
            "cmult_pn": cmult_pn,
            "sat_prem": float(g["sat_prem"].mean()),
            "sat_none": float(g["sat_none"].mean()),
            "top5_prem_pct": 100.0 * float(g["top5_prem"].mean()),
            "top5_none_pct": 100.0 * float(g["top5_none"].mean()),
            "top5_pn_pp": top5_pn,
        })
    sdf = pd.DataFrame(sum_rows)
    sum_csv = out_dir / "third_order_share_sweep_summary.csv"
    sdf.to_csv(sum_csv, index=False)

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(JULIA_DIR), text=True).strip()
    src_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "src"], cwd=str(JULIA_DIR), text=True).strip()
    src_dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src"], cwd=str(JULIA_DIR), text=True).strip())
    julia_ver = subprocess.check_output(["julia", "--version"], text=True).strip()
    with (out_dir / "run_provenance.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter", "value"])
        for k, v in [
            ("timestamp", datetime.now().isoformat()),
            ("julia_version", julia_ver),
            ("git_commit", git_commit),
            ("src_last_commit", src_commit),
            ("src_dirty", str(src_dirty).lower()),
            ("base_seed", BASE_SEED),
            ("n_runs", n_runs),
            ("n_agents", 1000),
            ("n_rounds", 60),
            ("n_cells", len(specs)),
            ("anchor_replay_max_surv_diff", f"{max_anchor_surv_diff:.2e}"),
            ("anchor_replay_max_vc_diff", f"{max_anchor_vc_diff:.2e}"),
        ]:
            w.writerow([k, v])

    print(f"\nDONE in {(time.time() - t0)/60:.2f} min ({time.time() - t0:.1f}s) | src_commit={src_commit[:7]} | src_dirty={src_dirty}", flush=True)
    print(sdf[["panel", "condition", "param_value", "pooled_surv_pct", "surv_pn_pp", "surv_pn_p", "nw_pn_k", "vc_pn", "vc_pn_p", "cmult_prem", "top5_prem_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
