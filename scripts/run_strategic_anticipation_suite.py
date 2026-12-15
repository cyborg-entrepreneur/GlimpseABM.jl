#!/usr/bin/env python3
"""Production runner for the Round 3 Strategic-Anticipation Tool-Symmetry Factorial.

Runs 33 pre-specified conditions across paired held-out markets using a pool of
persistent single-threaded Julia workers (zero TCP sockets, zero shared-GC
contention, zero external Python package dependencies).

Panel A (24 cells): Realistic tier-neutral burn (OPS = 1.5725, ops_mult = 1.85).
Panel B (9 cells):  Baseline burn continuity (OPS = 0.85, ops_mult = 1.00).

Usage from glimpse_abm/julia:
  DRY_RUN=1 python3 scripts/run_strategic_anticipation_suite.py
  N_AGENTS=1000 N_RUNS=50 N_ROUNDS=60 BASE_SEED=20260425 N_WORKERS=32 \
    OUTPUT_DIR=results/strategic_anticipation_r3 python3 scripts/run_strategic_anticipation_suite.py
"""
import csv
import datetime
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = Path(__file__).resolve().parent / "strategic_anticipation_worker.jl"

ALL4 = ["none", "basic", "advanced", "premium"]
AI3 = ["basic", "advanced", "premium"]
PREM = ["premium"]
REAL_M = 1.85  # OPS_COST_INTENSITY = 0.85 * 1.85 = 1.5725 (~$37k/mo uniform across tiers)

COLUMNS = [
    "condition", "base", "family", "run_idx", "seed", "tier", "tier_display",
    "surv", "nw", "inn_att", "inn_suc", "new_cmb", "niches", "inn_q",
    "invest_roic", "val_cap", "n_mat", "real_ret", "lat_mean", "top10_sight",
    "sat_mat", "cmult", "post_rival_ratio", "top5_conc",
    "inv_sh", "inn_sh", "exp_sh", "mnt_sh", "pivots",
    "fc_cor", "fc_nh", "fc_re",
]

MANIFEST_COLUMNS = [
    "condition", "base", "family", "follow", "pivot", "dcaw", "depth",
    "tiers", "cross", "full", "ch", "uplift", "chfixed", "calib",
    "ops_mult", "ops_cost_intensity", "free_ai", "description",
]

CELLS = [
    # Panel A1: Realistic tier-neutral burn (OPS = 1.5725), NF simultaneous base (18 cells)
    dict(name="REAL_NF_C0", base="NF", family="real_ref", follow=False, pivot=False, dcaw=0.0, depth=None, tiers=ALL4, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Reactive lock-in, no-follow simultaneous base, realistic tier-neutral burn."),
    dict(name="REAL_NF_C1", base="NF", family="real_ref", follow=False, pivot=True, dcaw=0.0, depth=None, tiers=ALL4, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Reactive + focal-I/K mid-horizon pivot, realistic burn."),
    dict(name="REAL_NF_DCAW1", base="NF", family="real_dcaw", follow=False, pivot=True, dcaw=1.0, depth=None, tiers=ALL4, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Observable current start-of-round I/K load aversion only + pivot (zero Level-k)."),
    dict(name="REAL_NF_C8_NOPIVOT", base="NF", family="real_sym", follow=False, pivot=False, dcaw=0.0, depth=2, tiers=ALL4, cross=True, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Symmetric strategic anticipation across all 4 tiers (depth 2, cross-tier), lock-in."),
    dict(name="REAL_NF_C8", base="NF", family="real_sym", follow=False, pivot=True, dcaw=0.0, depth=2, tiers=ALL4, cross=True, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Symmetric strategic anticipation across all 4 tiers (depth 2, cross-tier) + pivot."),
    dict(name="REAL_NF_C8_D1", base="NF", family="real_sym", follow=False, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Symmetric strategic anticipation (odd depth 1, cross-tier) + pivot."),
    dict(name="REAL_NF_C8_D3", base="NF", family="real_sym", follow=False, pivot=True, dcaw=0.0, depth=3, tiers=ALL4, cross=True, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Symmetric strategic anticipation (odd depth 3, cross-tier) + pivot."),
    dict(name="REAL_NF_C8F", base="NF", family="real_sym", follow=False, pivot=True, dcaw=0.0, depth=2, tiers=ALL4, cross=True, full=True, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Symmetric strategic depth 2 + strategic participation (abstain when crowded) + own ticket."),
    dict(name="REAL_NF_C8FH", base="NF", family="real_sym", follow=False, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Primary behavioral benchmark: symmetric full participation + Poisson Cognitive Hierarchy (tau=1.5)."),
    dict(name="REAL_NF_C8FH_U05", base="NF", family="real_cap", follow=False, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=0.5, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Continuously capability-scaled AI reasoning depth uplift (+1.0 expected step for frontier)."),
    dict(name="REAL_NF_C8FH_U10", base="NF", family="real_cap", follow=False, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=1.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Continuously capability-scaled AI reasoning depth uplift (+2.0 expected steps for frontier)."),
    dict(name="REAL_NF_C8FH_U15", base="NF", family="real_cap", follow=False, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=1.5, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Continuously capability-scaled AI reasoning depth uplift (+3.0 expected steps for frontier)."),
    dict(name="REAL_NF_C8K", base="NF", family="real_bounds", follow=False, pivot=True, dcaw=0.0, depth=2, tiers=ALL4, cross=True, full=False, ch=False, uplift=0.0, chfixed=0, calib=True, ops_mult=REAL_M, free_ai=False, desc="Symmetric strategic depth 2 with online empirically scale-calibrated entry forecasts."),
    dict(name="REAL_NF_C8_FREE", base="NF", family="real_cost", follow=False, pivot=True, dcaw=0.0, depth=2, tiers=ALL4, cross=True, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=True, desc="Symmetric strategic depth 2 with zero AI compute/API usage fees."),
    dict(name="REAL_NF_C8FH_FREE", base="NF", family="real_cost", follow=False, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=True, desc="Symmetric full Poisson CH (tau=1.5) with zero AI compute/API usage fees."),
    dict(name="REAL_NF_C8FH_U10_FREE", base="NF", family="real_cost", follow=False, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=1.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=True, desc="Capability-scaled depth uplift (+2 steps) with zero AI compute/API usage fees."),
    dict(name="REAL_NF_DIAG_C5_AI_ONLY", base="NF", family="real_diag", follow=False, pivot=True, dcaw=0.0, depth=2, tiers=AI3, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Explicitly labeled asymmetric confound diagnostic: AI tiers only strategic."),
    dict(name="REAL_NF_DIAG_C3_FRONTIER_ONLY", base="NF", family="real_diag", follow=False, pivot=True, dcaw=0.0, depth=2, tiers=PREM, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Explicitly labeled asymmetric confound diagnostic: frontier AI monopoly on strategic foresight."),
    # Panel A2: Realistic tier-neutral burn (OPS = 1.5725), SB submitted sequential mirrors (6 cells)
    dict(name="REAL_SB_C0", base="SB", family="real_ref", follow=True, pivot=False, dcaw=0.0, depth=None, tiers=ALL4, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Reactive lock-in, submitted sequential base, realistic burn."),
    dict(name="REAL_SB_C1", base="SB", family="real_ref", follow=True, pivot=True, dcaw=0.0, depth=None, tiers=ALL4, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Reactive + focal-I/K pivot, submitted sequential base, realistic burn."),
    dict(name="REAL_SB_DCAW1", base="SB", family="real_dcaw", follow=True, pivot=True, dcaw=1.0, depth=None, tiers=ALL4, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Observable current I/K load aversion only + pivot, submitted sequential base."),
    dict(name="REAL_SB_C8", base="SB", family="real_sym", follow=True, pivot=True, dcaw=0.0, depth=2, tiers=ALL4, cross=True, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Symmetric strategic depth 2 + pivot, submitted sequential base."),
    dict(name="REAL_SB_C8FH", base="SB", family="real_sym", follow=True, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=0.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Symmetric full Poisson CH (tau=1.5) + pivot, submitted sequential base."),
    dict(name="REAL_SB_C8FH_U10", base="SB", family="real_cap", follow=True, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=1.0, chfixed=0, calib=False, ops_mult=REAL_M, free_ai=False, desc="Capability-scaled depth uplift (+2 steps), submitted sequential base."),
    # Panel B: Baseline burn continuity (OPS = 0.85, ops_mult = 1.00) (9 cells)
    dict(name="BASE_NF_C0", base="NF", family="base_ref", follow=False, pivot=False, dcaw=0.0, depth=None, tiers=ALL4, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=1.00, free_ai=False, desc="Reactive lock-in, NF base, baseline burn continuity (OPS=0.85)."),
    dict(name="BASE_NF_C1", base="NF", family="base_ref", follow=False, pivot=True, dcaw=0.0, depth=None, tiers=ALL4, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=1.00, free_ai=False, desc="Reactive + pivot, NF base, baseline burn continuity."),
    dict(name="BASE_NF_DCAW1", base="NF", family="base_dcaw", follow=False, pivot=True, dcaw=1.0, depth=None, tiers=ALL4, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=1.00, free_ai=False, desc="Observable current I/K only + pivot, NF base, baseline burn continuity."),
    dict(name="BASE_NF_C8", base="NF", family="base_sym", follow=False, pivot=True, dcaw=0.0, depth=2, tiers=ALL4, cross=True, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=1.00, free_ai=False, desc="Symmetric strategic depth 2 + pivot, NF base, baseline burn continuity."),
    dict(name="BASE_NF_C8FH", base="NF", family="base_sym", follow=False, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=0.0, chfixed=0, calib=False, ops_mult=1.00, free_ai=False, desc="Symmetric full Poisson CH (tau=1.5) + pivot, NF base, baseline burn continuity."),
    dict(name="BASE_NF_C8FH_U10", base="NF", family="base_cap", follow=False, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=1.0, chfixed=0, calib=False, ops_mult=1.00, free_ai=False, desc="Capability-scaled depth uplift (+2 steps), NF base, baseline burn continuity."),
    dict(name="BASE_NF_C8_FREE", base="NF", family="base_cost", follow=False, pivot=True, dcaw=0.0, depth=2, tiers=ALL4, cross=True, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=1.00, free_ai=True, desc="Symmetric strategic depth 2, zero AI fees, NF base, baseline burn continuity."),
    dict(name="BASE_SB_C0", base="SB", family="base_ref", follow=True, pivot=False, dcaw=0.0, depth=None, tiers=ALL4, cross=False, full=False, ch=False, uplift=0.0, chfixed=0, calib=False, ops_mult=1.00, free_ai=False, desc="Canonical reactive baseline, SB sequential base, baseline burn continuity."),
    dict(name="BASE_SB_C8FH", base="SB", family="base_sym", follow=True, pivot=True, dcaw=0.0, depth=1, tiers=ALL4, cross=True, full=True, ch=True, uplift=0.0, chfixed=0, calib=False, ops_mult=1.00, free_ai=False, desc="Symmetric full Poisson CH (tau=1.5) + pivot, SB base, baseline burn continuity."),
]


def _safe_cmd(args):
    try:
        out = subprocess.check_output(args, cwd=str(PROJECT_DIR), stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def write_provenance(out_dir, n_agents, n_runs, n_rounds, base_seed, n_workers, selected_cells):
    run_tag = os.environ.get("RUN_TAG", "unset")
    sub_commit = os.environ.get("SUBMISSION_GIT_COMMIT", "unset")
    julia_ver = _safe_cmd(["julia", "--version"])
    git_commit = _safe_cmd(["git", "rev-parse", "HEAD"])
    git_branch = _safe_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    git_dirty = "false" if _safe_cmd(["git", "status", "--short"]) == "" else "true"
    git_code_dirty = (
        "false"
        if _safe_cmd(["git", "status", "--short", "--", "src", "scripts", "test", "arc", "Project.toml"]) == ""
        else "true"
    )
    rows = [
        ("script", "run_strategic_anticipation_suite.py"),
        ("generated_at", datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")),
        ("julia_version", julia_ver),
        ("workers", str(n_workers)),
        ("git_commit", git_commit),
        ("git_branch", git_branch),
        ("git_dirty", git_dirty),
        ("git_code_dirty", git_code_dirty),
        ("tier_label_semantics", "Internal key premium is displayed as frontier_ai in manuscript-facing columns."),
        ("BASE_SEED", str(base_seed)),
        ("CONDITIONS", os.environ.get("CONDITIONS", "").strip() or "all"),
        ("N_AGENTS", str(n_agents)),
        ("N_CONDITIONS", str(len(selected_cells))),
        ("N_ROUNDS", str(n_rounds)),
        ("N_RUNS", str(n_runs)),
        ("REAL_OPS_MULT", str(REAL_M)),
        ("RUN_TAG", run_tag),
        ("SUBMISSION_GIT_COMMIT", sub_commit),
        ("SUITE_SEED_MODE", "paired"),
    ]
    with open(Path(out_dir) / "run_provenance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["parameter", "value"])
        w.writerows(rows)


def write_manifest(out_dir, selected_cells):
    with open(Path(out_dir) / "strategic_anticipation_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        for c in selected_cells:
            w.writerow({
                "condition": c["name"],
                "base": c["base"],
                "family": c["family"],
                "follow": c["follow"],
                "pivot": c["pivot"],
                "dcaw": c["dcaw"],
                "depth": "" if c["depth"] is None else c["depth"],
                "tiers": ",".join(c["tiers"]),
                "cross": c["cross"],
                "full": c["full"],
                "ch": c["ch"],
                "uplift": c["uplift"],
                "chfixed": c["chfixed"],
                "calib": c["calib"],
                "ops_mult": c["ops_mult"],
                "ops_cost_intensity": round(0.85 * c["ops_mult"], 6),
                "free_ai": c["free_ai"],
                "description": c["desc"],
            })


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in COLUMNS})


class WorkerPool:
    def __init__(self, n_workers, heap_hint):
        self.procs = []
        worker_env = dict(os.environ)
        worker_env["OPENBLAS_NUM_THREADS"] = "1"
        worker_env["OMP_NUM_THREADS"] = "1"
        worker_env["MKL_NUM_THREADS"] = "1"
        t0 = time.time()
        print(f"Booting {n_workers} persistent single-threaded Julia workers (heap-size-hint={heap_hint})...", flush=True)
        for _ in range(n_workers):
            p = subprocess.Popen(
                [
                    "julia", "-t", "1", "--gcthreads=1",
                    f"--heap-size-hint={heap_hint}",
                    f"--project={PROJECT_DIR}",
                    str(WORKER_SCRIPT),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                env=worker_env,
                text=True,
                bufsize=1,
            )
            self.procs.append(p)
        for i, p in enumerate(self.procs):
            while True:
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError(f"Worker {i} died on startup (see stderr above)")
                if line.strip() == "READY":
                    break
        print(f"All {n_workers} workers READY in {time.time() - t0:.1f}s.", flush=True)

    def map_jobs(self, jobs):
        q = queue.Queue()
        for j in jobs:
            q.put(j)
        results = {}
        errors = []
        lock = threading.Lock()

        def loop(idx, proc):
            while True:
                try:
                    job = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    proc.stdin.write(json.dumps(job) + "\n")
                    proc.stdin.flush()
                    while True:
                        line = proc.stdout.readline()
                        if not line:
                            raise RuntimeError(f"Worker {idx} exited unexpectedly")
                        if line.startswith("RESULT "):
                            payload = json.loads(line[7:])
                            with lock:
                                results[payload["job_id"]] = payload
                            break
                except Exception as exc:
                    with lock:
                        errors.append(exc)
                    return

        threads = [threading.Thread(target=loop, args=(i, p)) for i, p in enumerate(self.procs)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if errors:
            raise errors[0]
        return [results[j["job_id"]] for j in jobs]

    def close(self):
        for p in self.procs:
            try:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
                p.wait(timeout=10)
            except Exception:
                p.kill()


def select_cells():
    filt = os.environ.get("CONDITIONS", "").strip()
    if not filt:
        return list(CELLS)
    wanted = [x.strip() for x in filt.split(",") if x.strip()]
    by_name = {c["name"]: c for c in CELLS}
    missing = [w for w in wanted if w not in by_name]
    if missing:
        raise SystemExit(f"FATAL: unknown CONDITIONS entries: {missing}")
    return [by_name[w] for w in wanted]


def main():
    dry_run = os.environ.get("DRY_RUN", "0") in ("1", "true", "TRUE", "yes")
    n_agents = int(os.environ.get("N_AGENTS", "1000"))
    n_rounds = int(os.environ.get("N_ROUNDS", "60"))
    n_runs = int(os.environ.get("N_RUNS", "50"))
    base_seed = int(os.environ.get("BASE_SEED", "20260425"))
    slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or "0")
    default_workers = 32 if slurm_cpus >= 64 else max(1, min(os.cpu_count() or 4, 8))
    n_workers = int(os.environ.get("N_WORKERS", str(default_workers)))
    heap_hint = os.environ.get("HEAP_SIZE_HINT", "2800M" if slurm_cpus >= 64 else "2400M")
    selected = select_cells()

    print("Round 3 Strategic-Anticipation Suite Manifest", flush=True)
    print(f"N_AGENTS={n_agents}  N_ROUNDS={n_rounds}  N_RUNS={n_runs}  BASE_SEED={base_seed}  CELLS={len(selected)}  WORKERS={n_workers}", flush=True)
    for i, c in enumerate(selected, 1):
        print(f"{i:2d}. {c['name']:<30} {c['family']:<12} base={c['base']} ops={0.85*c['ops_mult']:.4f} | {c['desc']}", flush=True)

    if dry_run:
        pool = WorkerPool(1, heap_hint)
        try:
            jobs = [
                dict(
                    job_id=i, mode="preflight", condition=c["name"], base=c["base"], family=c["family"],
                    run_idx=1, seed=base_seed + 1, n_agents=n_agents, n_rounds=n_rounds,
                    follow=c["follow"], pivot=c["pivot"], dcaw=c["dcaw"], depth=c["depth"],
                    tiers=c["tiers"], cross=c["cross"], full=c["full"], ch=c["ch"],
                    uplift=c["uplift"], chfixed=c["chfixed"], calib=c["calib"],
                    ops_mult=c["ops_mult"], free_ai=c["free_ai"],
                )
                for i, c in enumerate(selected)
            ]
            res = pool.map_jobs(jobs)
            assert all(r.get("ok") for r in res)
        finally:
            pool.close()
        print(f"\nConfig preflight: all {len(selected)} strategic anticipation configs build cleanly.", flush=True)
        return

    out_dir = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_DIR / "results" / "strategic_anticipation_r3")))
    per_cond_dir = out_dir / "per_condition"
    per_cond_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(out_dir, selected)
    write_provenance(out_dir, n_agents, n_runs, n_rounds, base_seed, n_workers, selected)

    seeds = list(range(base_seed + 1, base_seed + n_runs + 1))
    pool = WorkerPool(min(n_workers, max(1, n_runs)), heap_hint)
    all_rows = []
    t0 = time.time()
    try:
        for idx, c in enumerate(selected, 1):
            tc = time.time()
            jobs = [
                dict(
                    job_id=i, mode="full", condition=c["name"], base=c["base"], family=c["family"],
                    run_idx=i + 1, seed=s, n_agents=n_agents, n_rounds=n_rounds,
                    follow=c["follow"], pivot=c["pivot"], dcaw=c["dcaw"], depth=c["depth"],
                    tiers=c["tiers"], cross=c["cross"], full=c["full"], ch=c["ch"],
                    uplift=c["uplift"], chfixed=c["chfixed"], calib=c["calib"],
                    ops_mult=c["ops_mult"], free_ai=c["free_ai"],
                )
                for i, s in enumerate(seeds)
            ]
            res = pool.map_jobs(jobs)
            rows = [r for item in res for r in item["rows"]]
            write_csv(per_cond_dir / f"{c['name']}.csv", rows)
            all_rows.extend(rows)

            by_t = {t: [r for r in rows if r["tier"] == t] for t in ALL4}
            pool_s = sum(r["surv"] for r in rows) / len(rows) * 100.0
            pn = sum((by_t["premium"][i]["surv"] - by_t["none"][i]["surv"]) * 100.0 for i in range(n_runs)) / n_runs
            pa = sum((by_t["premium"][i]["surv"] - by_t["advanced"][i]["surv"]) * 100.0 for i in range(n_runs)) / n_runs
            nw = sum((by_t["premium"][i]["nw"] - by_t["none"][i]["nw"]) / 1000.0 for i in range(n_runs)) / n_runs
            vcs = [
                by_t["premium"][i]["val_cap"] - by_t["none"][i]["val_cap"]
                for i in range(n_runs)
                if by_t["premium"][i]["val_cap"] is not None and by_t["none"][i]["val_cap"] is not None
            ]
            vc = sum(vcs) / len(vcs) if vcs else math.nan
            print(
                f"[{idx:2d}/{len(selected)}] {c['name']:<30} ({time.time()-tc:5.1f}s) | "
                f"pool={pool_s:5.1f}% | P-N={pn:+6.2f}pp | P-A={pa:+6.2f}pp | NW={nw:+7.1f}k | VC={vc:+6.3f}",
                flush=True,
            )

        master = out_dir / "strategic_anticipation_per_run.csv"
        write_csv(master, all_rows)
        print(f"\nALL {len(selected)} CONDITIONS COMPLETE ({len(all_rows)} rows) in {(time.time()-t0)/60:.1f} min -> {master}", flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
