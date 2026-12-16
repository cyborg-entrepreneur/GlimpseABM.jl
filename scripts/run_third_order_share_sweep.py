#!/usr/bin/env python3
"""Multi-process Python driver launching persistent single-threaded Julia workers
(zero shared-GC contention) for Core Suite #6:
Three-Level GPS Strategic Diffusion, Frontier Adoption-Share & Endogenous Strategic Adoption Sweep.

Runs directly on the frozen canonical engine (commit 82ac982, zero src/ edits).
All 23 conditions run across 50 paired markets (BASE_SEED=20260425, N=1,000, 60 rounds):

  Panel A — strategic_diffusion (5 cells, balanced 250x4, REAL_NF, depth=2, focal-I/K pivot ON):
    DIFF_25_FRONTIER_ONLY_SELF   [50-seed ARC anchor == REAL_NF_DIAG_C3_FRONTIER_ONLY]
    DIFF_25_FRONTIER_ONLY_CROSS  (25%, Frontier only, cross-tier)
    DIFF_50_FRONTIER_ADV         (50%, Frontier + Advanced, cross-tier)
    DIFF_75_ALL_AI               (75%, all 3 AI tiers, cross-tier)
    DIFF_100_ALL_TIERS           [50-seed ARC anchor == REAL_NF_C8]

  Panel B — frontier_share_strategic (7 cells, primary symmetric REAL_NF_C8FH, f in {2,5,10,15,20,25,50}%):
    SHARE_STRAT_F02 .. SHARE_STRAT_F50  [F25 50-seed ARC anchor == REAL_NF_C8FH]

  Panel C — frontier_share_reactive (7 cells, canonical reactive BASELINE, f in {2,5,10,15,20,25,50}%):
    SHARE_REACT_F02 .. SHARE_REACT_F50  [F25 50-seed ARC anchor == BASE_SB_C0]

  Panel D — endogenous_strategic_adoption (4 cells, AGENT_AI_MODE="emergent", 100% start at "none"):
    ADOPT_STRAT_REAL_C8FH        (Primary symmetric strategic REAL_NF_C8FH, OPS=1.5725, priced)
    ADOPT_STRAT_REAL_C8FH_FREE   (Primary symmetric strategic REAL_NF_C8FH, OPS=1.5725, FREE_AI)
    ADOPT_STRAT_BASE_C8FH        (Baseline-burn continuity BASE_NF_C8FH, OPS=0.85, priced)
    ADOPT_STRAT_BASE_C8FH_FREE   (Baseline-burn continuity BASE_NF_C8FH, OPS=0.85, FREE_AI)

Usage (from the Julia package root):
  SWEEP_N_RUNS=50 SWEEP_WORKERS=10 python3 scripts/run_third_order_share_sweep.py
  DRY_RUN=1 python3 scripts/run_third_order_share_sweep.py

If ARC_SA_PER_RUN points to an existing strategic_anticipation_per_run.csv, the 4 balanced (25%)
anchor cells verify seed 1 live (<= 1e-12) and reuse seeds 1..N_RUNS; otherwise all 23 cells run live.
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
RUN_TAG = os.environ.get("RUN_TAG", "flux_r3_20261213_v2")
DEFAULT_ARC_SA = (
    JULIA_DIR
    / "results"
    / f"strategic_anticipation_flux_r3_{RUN_TAG}"
    / "strategic_anticipation_per_run.csv"
)
DEFAULT_OUT_DIR = JULIA_DIR / "results" / f"third_order_gps_flux_r3_{RUN_TAG}"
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
        return float("nan"), float("nan"), float("nan"), float("nan")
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
    # Panel A: Strategic-Foresight Diffusion Ladder (balanced 250x4, REAL_NF, depth=2, pivot=true)
    specs.append(dict(panel="strategic_diffusion", design="fixed_mixed", condition="DIFF_25_FRONTIER_ONLY_SELF", param_value=0.25, frontier_share=0.25, ops_mult=REAL_OPS_MULT, free_ai=False, follow=False, pivot=True, ts_enabled=True, depth=2, ts_tiers=["premium"], cross=False, full=False, ch=False))
    specs.append(dict(panel="strategic_diffusion", design="fixed_mixed", condition="DIFF_25_FRONTIER_ONLY_CROSS", param_value=0.25, frontier_share=0.25, ops_mult=REAL_OPS_MULT, free_ai=False, follow=False, pivot=True, ts_enabled=True, depth=2, ts_tiers=["premium"], cross=True, full=False, ch=False))
    specs.append(dict(panel="strategic_diffusion", design="fixed_mixed", condition="DIFF_50_FRONTIER_ADV", param_value=0.50, frontier_share=0.25, ops_mult=REAL_OPS_MULT, free_ai=False, follow=False, pivot=True, ts_enabled=True, depth=2, ts_tiers=["premium", "advanced"], cross=True, full=False, ch=False))
    specs.append(dict(panel="strategic_diffusion", design="fixed_mixed", condition="DIFF_75_ALL_AI", param_value=0.75, frontier_share=0.25, ops_mult=REAL_OPS_MULT, free_ai=False, follow=False, pivot=True, ts_enabled=True, depth=2, ts_tiers=["premium", "advanced", "basic"], cross=True, full=False, ch=False))
    specs.append(dict(panel="strategic_diffusion", design="fixed_mixed", condition="DIFF_100_ALL_TIERS", param_value=1.00, frontier_share=0.25, ops_mult=REAL_OPS_MULT, free_ai=False, follow=False, pivot=True, ts_enabled=True, depth=2, ts_tiers=["premium", "advanced", "basic", "none"], cross=True, full=False, ch=False))

    # Panel B: Frontier Population-Share Sweep under Primary Symmetric Strategic Benchmark (REAL_NF_C8FH)
    for f in (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50):
        pct = int(round(100 * f))
        specs.append(dict(panel="frontier_share_strategic", design="fixed_mixed", condition=f"SHARE_STRAT_F{pct:02d}", param_value=f, frontier_share=f, ops_mult=REAL_OPS_MULT, free_ai=False, follow=False, pivot=True, ts_enabled=True, depth=1, ts_tiers=["premium", "advanced", "basic", "none"], cross=True, full=True, ch=True))

    # Panel C: Frontier Population-Share Sweep under Canonical Reactive Baseline (BASELINE)
    for f in (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50):
        pct = int(round(100 * f))
        specs.append(dict(panel="frontier_share_reactive", design="fixed_mixed", condition=f"SHARE_REACT_F{pct:02d}", param_value=f, frontier_share=f, ops_mult=1.0, free_ai=False, follow=True, pivot=False, ts_enabled=False, depth=0, ts_tiers=[], cross=False, full=False, ch=False))

    # Panel D: Endogenous AI-Tier Adoption under Symmetric Strategic Anticipation (emergent, 100% start at "none")
    specs.append(dict(panel="endogenous_strategic_adoption", design="emergent", condition="ADOPT_STRAT_REAL_C8FH", param_value=0.0, frontier_share=0.0, ops_mult=REAL_OPS_MULT, free_ai=False, follow=False, pivot=True, ts_enabled=True, depth=1, ts_tiers=["premium", "advanced", "basic", "none"], cross=True, full=True, ch=True))
    specs.append(dict(panel="endogenous_strategic_adoption", design="emergent", condition="ADOPT_STRAT_REAL_C8FH_FREE", param_value=0.0, frontier_share=0.0, ops_mult=REAL_OPS_MULT, free_ai=True, follow=False, pivot=True, ts_enabled=True, depth=1, ts_tiers=["premium", "advanced", "basic", "none"], cross=True, full=True, ch=True))
    specs.append(dict(panel="endogenous_strategic_adoption", design="emergent", condition="ADOPT_STRAT_BASE_C8FH", param_value=0.0, frontier_share=0.0, ops_mult=1.0, free_ai=False, follow=False, pivot=True, ts_enabled=True, depth=1, ts_tiers=["premium", "advanced", "basic", "none"], cross=True, full=True, ch=True))
    specs.append(dict(panel="endogenous_strategic_adoption", design="emergent", condition="ADOPT_STRAT_BASE_C8FH_FREE", param_value=0.0, frontier_share=0.0, ops_mult=1.0, free_ai=True, follow=False, pivot=True, ts_enabled=True, depth=1, ts_tiers=["premium", "advanced", "basic", "none"], cross=True, full=True, ch=True))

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
        pooled_nw = float(g["nw"].mean())
        s_none, s_basic, s_adv, s_prem = (
            float(g.loc["none", "surv"]),
            float(g.loc["basic", "surv"]),
            float(g.loc["advanced", "surv"]),
            float(g.loc["premium", "surv"]),
        )
        tot_s = s_none + s_basic + s_adv + s_prem
        rows.append({
            "panel": spec["panel"],
            "design": spec["design"],
            "condition": spec["condition"],
            "param_value": float(spec["frontier_share"]),
            "param_display": float(spec["param_value"]),
            "run_idx": r,
            "seed": seed,
            "n_prem": 250,
            "share_none": 0.25,
            "share_basic": 0.25,
            "share_adv": 0.25,
            "share_prem": 0.25,
            "alive_share_none": s_none / tot_s if tot_s > 0 else float("nan"),
            "alive_share_basic": s_basic / tot_s if tot_s > 0 else float("nan"),
            "alive_share_adv": s_adv / tot_s if tot_s > 0 else float("nan"),
            "alive_share_prem": s_prem / tot_s if tot_s > 0 else float("nan"),
            "pooled_surv": pooled_surv,
            "pooled_nw": pooled_nw,
            "surv_none": s_none,
            "surv_basic": s_basic,
            "surv_adv": s_adv,
            "surv_prem": s_prem,
            "nw_none": float(g.loc["none", "nw"]),
            "nw_basic": float(g.loc["basic", "nw"]),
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
    n_runs = int(os.environ.get("SWEEP_N_RUNS", os.environ.get("N_RUNS", "50")))
    n_workers = int(os.environ.get("SWEEP_WORKERS", os.environ.get("N_WORKERS", str(max(1, min(os.cpu_count() or 4, 10))))))
    heap_hint = os.environ.get("HEAP_SIZE_HINT", "1800M")
    out_dir = Path(os.environ.get("SWEEP_OUT_DIR", os.environ.get("OUTPUT_DIR", str(DEFAULT_OUT_DIR))))
    dry_run = os.environ.get("DRY_RUN", "0") == "1"

    specs = build_specs()
    if dry_run:
        print(f"DRY_RUN OK: {len(specs)} conditions configured (N_RUNS={n_runs}, N_WORKERS={n_workers}):")
        for idx, s in enumerate(specs, 1):
            anchor = f" [anchor={ANCHOR_MAP[s['condition']]}]" if s["condition"] in ANCHOR_MAP else ""
            print(f"  {idx:02d}. {s['panel']:29s} | {s['design']:11s} | {s['condition']}{anchor}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    arc_path_env = os.environ.get("ARC_SA_PER_RUN", str(DEFAULT_ARC_SA))
    arc_path = Path(arc_path_env) if arc_path_env else None
    arc_df = pd.read_csv(arc_path) if (arc_path is not None and arc_path.is_file()) else None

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

    # Longest jobs first (strategic + high share / emergent) for optimal multi-worker load balancing
    live_jobs.sort(key=lambda x: (0 if x["ts_enabled"] else 1, 0 if x["design"] == "emergent" else 1, -x["frontier_share"], x["run_idx"]))

    n_live = len(live_jobs)
    mode_desc = f"{len(specs) - len(anchor_r1_arc)} live + {len(anchor_r1_arc)} ARC-verified anchors"
    print(
        f"Core Suite #6 — Three-Level GPS & Adoption Production Sweep | cells={len(specs)} ({mode_desc}) "
        f"| seeds={n_runs} | live_runs={n_live} | workers={n_workers} | out={out_dir}",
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
                f"--heap-size-hint={heap_hint}",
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
                        elapsed = time.time() - t0
                        rate = c / max(elapsed, 1e-6)
                        eta_min = (n_live - c) / max(rate, 1e-6) / 60.0
                        print(
                            f"  progress: {c}/{n_live} ({elapsed:.1f}s elapsed, {rate:.2f} runs/s, ETA ~{eta_min:.1f}m)",
                            flush=True,
                        )
        finally:
            try:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
            except Exception:
                pass
            proc.wait(timeout=20)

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
        print(
            f"Anchor verification PASS ({len(anchor_checks)}/{len(anchor_checks)}): "
            f"max_surv_diff={max_anchor_surv_diff:.2e}, max_vc_diff={max_anchor_vc_diff:.2e}",
            flush=True,
        )

    all_results = reused_results + live_results
    expected_rows = len(specs) * n_runs
    assert len(all_results) == expected_rows, f"Expected {expected_rows} rows, got {len(all_results)}"

    cond_order = {s["condition"]: idx for idx, s in enumerate(specs)}
    df = pd.DataFrame(all_results)
    df["_ord"] = df["condition"].map(cond_order)
    df = df.sort_values(["_ord", "run_idx"]).drop(columns=["_ord"])

    # Primary canonical filenames + legacy alias filenames for backward compatibility
    per_run_csv = out_dir / "third_order_gps_per_run.csv"
    df.to_csv(per_run_csv, index=False)
    df.to_csv(out_dir / "third_order_share_sweep_per_run.csv", index=False)

    sum_rows = []
    for s in specs:
        panel, design, cond = s["panel"], s["design"], s["condition"]
        g = df[(df["panel"] == panel) & (df["condition"] == cond)]
        ps_mean, ps_lo, ps_hi, _ = paired_t_summary(100.0 * g["pooled_surv"].to_numpy(dtype=float))
        pnw_mean, pnw_lo, pnw_hi, _ = paired_t_summary(g["pooled_nw"].to_numpy(dtype=float) / 1e6)
        sh_none, _, _, _ = paired_t_summary(100.0 * g["share_none"].to_numpy(dtype=float))
        sh_basic, _, _, _ = paired_t_summary(100.0 * g["share_basic"].to_numpy(dtype=float))
        sh_adv, _, _, _ = paired_t_summary(100.0 * g["share_adv"].to_numpy(dtype=float))
        sh_prem, sh_prem_lo, sh_prem_hi, _ = paired_t_summary(100.0 * g["share_prem"].to_numpy(dtype=float))
        al_prem, _, _, _ = paired_t_summary(100.0 * g["alive_share_prem"].to_numpy(dtype=float))

        if design == "fixed_mixed":
            surv_pn, surv_pn_lo, surv_pn_hi, surv_pn_p = paired_t_summary(
                100.0 * (g["surv_prem"].to_numpy(dtype=float) - g["surv_none"].to_numpy(dtype=float))
            )
            surv_pa, _, _, surv_pa_p = paired_t_summary(
                100.0 * (g["surv_prem"].to_numpy(dtype=float) - g["surv_adv"].to_numpy(dtype=float))
            )
            nw_pn, nw_pn_lo, nw_pn_hi, nw_pn_p = paired_t_summary(
                (g["nw_prem"].to_numpy(dtype=float) - g["nw_none"].to_numpy(dtype=float)) / 1000.0
            )
            vc_pn, vc_pn_lo, vc_pn_hi, vc_pn_p = paired_t_summary(
                g["vc_prem"].to_numpy(dtype=float) - g["vc_none"].to_numpy(dtype=float)
            )
            cmult_pn, _, _, _ = paired_t_summary(
                g["cmult_prem"].to_numpy(dtype=float) - g["cmult_none"].to_numpy(dtype=float)
            )
            top5_pn, _, _, _ = paired_t_summary(
                100.0 * (g["top5_prem"].to_numpy(dtype=float) - g["top5_none"].to_numpy(dtype=float))
            )
        else:
            surv_pn = surv_pn_lo = surv_pn_hi = surv_pn_p = float("nan")
            surv_pa = surv_pa_p = float("nan")
            nw_pn = nw_pn_lo = nw_pn_hi = nw_pn_p = float("nan")
            vc_pn = vc_pn_lo = vc_pn_hi = vc_pn_p = float("nan")
            cmult_pn = top5_pn = float("nan")

        sum_rows.append({
            "panel": panel,
            "design": design,
            "condition": cond,
            "source": f"ARC_82ac982:{ANCHOR_MAP[cond]}" if cond in anchor_r1_arc else "LOCAL_82ac982_LIVE",
            "param_value": float(g["param_display"].iloc[0]),
            "n_runs": len(g),
            "n_prem_per_market": float(g["n_prem"].mean()),
            "share_none_pct": sh_none,
            "share_basic_pct": sh_basic,
            "share_adv_pct": sh_adv,
            "share_prem_pct": sh_prem,
            "share_prem_lo_pct": sh_prem_lo,
            "share_prem_hi_pct": sh_prem_hi,
            "alive_share_prem_pct": al_prem,
            "pooled_surv_pct": ps_mean,
            "pooled_surv_lo_pct": ps_lo,
            "pooled_surv_hi_pct": ps_hi,
            "pooled_nw_m": pnw_mean,
            "pooled_nw_lo_m": pnw_lo,
            "pooled_nw_hi_m": pnw_hi,
            "surv_none_pct": 100.0 * float(np.nanmean(g["surv_none"].to_numpy(dtype=float))),
            "surv_prem_pct": 100.0 * float(np.nanmean(g["surv_prem"].to_numpy(dtype=float))),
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
            "cmult_prem": float(np.nanmean(g["cmult_prem"].to_numpy(dtype=float))),
            "cmult_none": float(np.nanmean(g["cmult_none"].to_numpy(dtype=float))),
            "cmult_pn": cmult_pn,
            "sat_prem": float(np.nanmean(g["sat_prem"].to_numpy(dtype=float))),
            "sat_none": float(np.nanmean(g["sat_none"].to_numpy(dtype=float))),
            "top5_prem_pct": 100.0 * float(np.nanmean(g["top5_prem"].to_numpy(dtype=float))),
            "top5_none_pct": 100.0 * float(np.nanmean(g["top5_none"].to_numpy(dtype=float))),
            "top5_pn_pp": top5_pn,
        })
    sdf = pd.DataFrame(sum_rows)
    sum_csv = out_dir / "third_order_gps_summary.csv"
    sdf.to_csv(sum_csv, index=False)
    sdf.to_csv(out_dir / "third_order_share_sweep_summary.csv", index=False)

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(JULIA_DIR), text=True).strip()
    src_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", "src"], cwd=str(JULIA_DIR), text=True).strip()
    src_dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src"], cwd=str(JULIA_DIR), text=True).strip())
    julia_ver = subprocess.check_output(["julia", "--version"], text=True).strip()
    with (out_dir / "run_provenance.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter", "value"])
        for k, v in [
            ("timestamp", datetime.now().isoformat()),
            ("run_tag", RUN_TAG),
            ("julia_version", julia_ver),
            ("git_commit", git_commit),
            ("src_last_commit", src_commit),
            ("src_dirty", str(src_dirty).lower()),
            ("base_seed", BASE_SEED),
            ("n_runs", n_runs),
            ("n_agents", 1000),
            ("n_rounds", 60),
            ("n_cells", len(specs)),
            ("n_unique_new_cells", len(specs) - len(anchor_r1_arc)),
            ("n_anchor_cells", len(anchor_r1_arc)),
            ("anchor_replay_max_surv_diff", f"{max_anchor_surv_diff:.2e}"),
            ("anchor_replay_max_vc_diff", f"{max_anchor_vc_diff:.2e}"),
        ]:
            w.writerow([k, v])

    # Write fail-closed suite validation CSV matching core R3 suites
    share_sums = df["share_none"] + df["share_basic"] + df["share_adv"] + df["share_prem"]
    max_share_err = float(np.max(np.abs(share_sums - 1.0)))
    fixed_sdf = sdf[sdf["design"] == "fixed_mixed"]
    val_rows = [
        ("src_canonical_commit", src_commit, "82ac9826ec6ec2b69d9717e78d4e0bfae4b745bf", "pass" if src_commit.startswith("82ac982") else "fail"),
        ("src_clean_tree", str(src_dirty).lower(), "false", "pass" if not src_dirty else "fail"),
        ("cell_count", str(len(sdf)), str(len(specs)), "pass" if len(sdf) == len(specs) else "fail"),
        ("per_run_row_count", str(len(df)), str(expected_rows), "pass" if len(df) == expected_rows else "fail"),
        ("anchor_surv_replay_exact", f"{max_anchor_surv_diff:.2e}", "0.00e+00", "pass" if max_anchor_surv_diff == 0.0 else "fail"),
        ("anchor_vc_replay_tol", f"{max_anchor_vc_diff:.2e}", "<=1e-12", "pass" if max_anchor_vc_diff <= 1e-12 else "fail"),
        ("tier_shares_sum_to_one", f"{max_share_err:.2e}", "<=1e-10", "pass" if max_share_err <= 1e-10 else "fail"),
        ("fixed_cells_finite_stats", str(int(fixed_sdf["surv_pn_pp"].notna().sum())), str(len(fixed_sdf)), "pass" if fixed_sdf["surv_pn_pp"].notna().all() and fixed_sdf["vc_pn"].notna().all() else "fail"),
    ]
    with (out_dir / "third_order_gps_validation.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["check", "observed", "expected", "status"])
        w.writerows(val_rows)
    assert all(r[3] == "pass" for r in val_rows), f"Validation failed: {val_rows}"

    print(f"\nDONE in {(time.time() - t0)/60:.1f} min -> {sum_csv}", flush=True)
    for _, r in sdf.iterrows():
        if r["design"] == "fixed_mixed":
            print(
                f"  {r['panel']:24s} | {r['condition']:28s} | pool={r['pooled_surv_pct']:5.1f}% | "
                f"P-N={r['surv_pn_pp']:+6.2f}pp (p={r['surv_pn_p']:.4g}) | "
                f"NW={r['nw_pn_k']:+6.0f}k (p={r['nw_pn_p']:.4g}) | "
                f"VC={r['vc_pn']:+.3f} (p={r['vc_pn_p']:.3g})"
            )
        else:
            print(
                f"  {r['panel']:24s} | {r['condition']:28s} | pool={r['pooled_surv_pct']:5.1f}% | "
                f"shares N/B/A/P={r['share_none_pct']:.1f}/{r['share_basic_pct']:.1f}/{r['share_adv_pct']:.1f}/{r['share_prem_pct']:.1f}% "
                f"(alive P={r['alive_share_prem_pct']:.1f}%) | popNW=${r['pooled_nw_m']:.3f}M"
            )


if __name__ == "__main__":
    main()
