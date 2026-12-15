# Flux ARC Production Run (Round 3 Remediated Package)

The canonical Round 3 (`2026-12-12`) launcher submits one provenance-linked
five-job package on the remediated engine (fixed-tier audit Issues #1–#6,
strict zero-effect placebo gating, and the audited tool-symmetry strategic
layer with observable private reach and tier-accurate lagged coverage). Four
compute jobs run independently; a fifth analysis and provenance gate starts
only after all four succeed (`afterok`).

| Job | Production scope | Expected simulations |
| --- | --- | ---: |
| 1. Full reviewer suite (`job_flux_r3_full_20261212.sh`) | 87 expanded fixed-tier conditions + 14 adoption/supplemental addenda, 50 paired seeds each | 5,050 |
| 2. Capacity identification (`job_flux_r3_capacity_20261212.sh`) | 33 pure-I/K cells, 50 paired seeds each | 1,650 |
| 3. Strategic post hoc (`job_flux_r3_posthoc_20261212.sh`) | 9 counterfactual conditions, 50 paired seeds each | 450 |
| 4. R3 Strategic anticipation (`job_flux_r3_strategic_20261212.sh`) | 33 conditions (24 realistic tier-neutral burn `OPS=1.5725` + 9 baseline burn continuity `OPS=0.85`), 50 paired seeds each | 1,650 |
| 5. Post-run validation gate (`job_flux_r3_postrun_analysis_20261212.sh`) | Provenance validation + core, performative, post hoc, and strategic anticipation analyses | 0 |

Total: **8,800 simulations** (`8,800,000` founder histories; `N = 1,000`, `R = 60`, `BASE_SEED = 20260425`, paired seeds `20260426:20260475`).

## Submit

From `glimpse_abm/julia` on ARC:

```bash
bash arc/setup_arc.sh
RUN_TAG=flux_r3_20261212_v1 bash arc/submit_flux_r3_arc_20261212.sh
```

The wrapper requires a clean `src`, `scripts`, `test`, `arc`, and `Project.toml`
tree, records the exact Git commit, and passes that identity to every job. Do
not use `ALLOW_DIRTY_CODE=1` for a manuscript production run.

The submission record is written to `results/arc/flux_r3_submit_<RUN_TAG>.env`.
The final validation gate writes:

- `results/flux_r3_arc_analysis_<RUN_TAG>/provenance_validation.csv`
- `results/flux_r3_arc_analysis_<RUN_TAG>/core/`
- `results/flux_r3_arc_analysis_<RUN_TAG>/performativity/`
- `results/flux_r3_arc_analysis_<RUN_TAG>/strategic_posthoc/`
- `results/flux_r3_arc_analysis_<RUN_TAG>/strategic_anticipation/`

## Preflight and Recovery

Each compute job runs an ARC-side dry-run/config preflight and focused
production-path regression tests before launching compute. The strategic
anticipation job runs 32 persistent single-threaded Julia workers
(`OPENBLAS_NUM_THREADS=1`, `--gcthreads=1`, `--heap-size-hint=2800M`) on a
64-core / 120 GB node to eliminate multi-threaded GC contention.

The post-run analysis gate depends on `afterok` across all four compute jobs
and fails closed if any of the five output directories has a mismatched run
tag, commit hash, dirty code tree, or unexpected condition/seed count.
Whole-tree dirtiness is recorded separately because ARC may legitimately
regenerate `Manifest.toml` for `Julia/1.11.3-linux-x86_64`.
