# Reproducing Certified Round 3 Results & Archival Revisions

This guide documents exact launch settings and verification commands for the **certified Round 3 production package** (`RUN_TAG = flux_r3_20261213_v2`, canonical engine `src/` byte-identical to commit `82ac982`), as well as how to check out and audit the preserved **Round 1** and **Round 2** archival tags.

---

## 1. Certified Round 3 Production Package (`flux_r3_20261213_v2`)

All six Round 3 core production suites execute from a single frozen `src/` tree (`82ac982` in the development monorepo; byte-identical `17/17` `src/*.jl` files here in standalone `GlimpseABM.jl`) across **50 paired held-out markets** (`BASE_SEED = 20260425`, seeds `20260426–20260475`, `N_AGENTS = 1000`, `N_ROUNDS = 60`), totaling **9,750 unique paired markets** (`9,750,000` founder histories; `9,950` total suite-cell runs including 4×50 cross-suite anchor verifications):

1. **Expanded fixed-tier robustness battery (`expanded` preset):** 86 fixed mixed-tier conditions (`84` unique Holm-family contrasts + 2 saturation-verification probes; `79 / 84` Holm-significantly negative) + 1 emergent baseline = 87 conditions (`4,350` markets).
2. **Endogenous adoption & addenda (`adoption` preset):** 14 conditions (`700` markets).
3. **Capacity-identification grid:** 33 cells (`1,650` markets).
4. **Post-hoc strategic counterfactuals:** 9 cells matched to simultaneous `POSTHOC_BASELINE` (`450` markets).
5. **Strategic-anticipation tool-symmetry factorial:** 33 pre-specified cells (`1,650` markets; 24 realistic tier-neutral burn `OPS = 1.5725` + 9 baseline burn continuity `OPS = 0.85`, decomposing exit/pivot, simultaneous `NF` vs. sequential `SB`, unilateral vs. symmetric anticipation, Poisson cognitive hierarchy $\tau = 1.5$, depth uplifts `+1/+2/+3`, calibrated forecasts, and free AI).
6. **Core Suite #6 — Strategic Diffusion, Exogenous Adoption-Share & Endogenous Strategic Adoption (50 paired seeds):** 23 cells (`1,150` market evaluations; `19` new unique conditions = `950` new paired markets + `4` overlapping balanced 25%-Frontier ARC anchor cells verified live at `max |Δsurv| = 0.00e+00`, `max |ΔVC| = 1.11e-16`), covering: Panel A strategic-foresight diffusion (`25% → 100%`, 5 cells), Panel B symmetric-strategic Frontier population share (`2%–50%` incl. `20%`, 7 cells), Panel C reactive baseline Frontier population share (`2%–50%` incl. `20%`, 7 cells), and Panel D endogenous AI-tier adoption under symmetric strategic anticipation (`ADOPT_STRAT_REAL_C8FH`, `ADOPT_STRAT_REAL_C8FH_FREE`, `ADOPT_STRAT_BASE_C8FH`, `ADOPT_STRAT_BASE_C8FH_FREE`, 4 cells). In addition, a targeted 4-cell × 50-seed follow-up verification crossing Layer 4 endogenous opportunity creation with `REAL_NF_C8FH` (200 markets + `REAL_NF_C8FH` anchor exact within float64 precision) is archived under `manifests/r3_20261213_v2/layer4_crossed_c8fh/`.

### Exact Round 3 Launch Commands

Run from the repository root in a clean shell:

```bash
export N_AGENTS=1000 N_ROUNDS=60 N_RUNS=50 BASE_SEED=20260425
export SUITE_SEED_MODE=paired
export NICHE_CANONICAL=on NICHE_SIGMA=1.5 NICHE_OPS=0.85 DERIVED_GATE=0.55
export OPTION_B_TAIL=off HEAVY_TAIL_RETURNS=off
export RUN_TAG=flux_r3_20261213_v2
unset CONDITIONS DRY_RUN

# Suite 1: Expanded fixed-tier robustness battery (87 conditions x 50 seeds)
SUITE_PRESET=expanded VENTURE_PANEL=1 \
  OUTPUT_DIR=results/reviewer_robustness_flux_r3_${RUN_TAG} \
  julia --threads=auto --project=. scripts/run_reviewer_robustness_suite.jl

# Suite 2: Endogenous adoption & fixed-tier addenda (14 conditions x 50 seeds)
SUITE_PRESET=adoption VENTURE_PANEL=1 \
  OUTPUT_DIR=results/reviewer_adoption_flux_r3_${RUN_TAG} \
  julia --threads=auto --project=. scripts/run_reviewer_robustness_suite.jl

# Suite 3: 33-cell capacity identification grid
OUTPUT_DIR=results/capacity_identification_flux_r3_${RUN_TAG} \
  julia --threads=auto --project=. scripts/run_capacity_identification_sweep.jl

# Suite 4: 9-cell post-hoc strategic counterfactuals (simultaneous NF matched)
OUT_DIR=results/posthoc_strategic_flux_r3_${RUN_TAG} \
  julia --threads=auto --project=. scripts/run_posthoc_strategic_counterfactuals.jl

# Suite 5: 33-cell strategic-anticipation tool-symmetry factorial (multi-process pool)
OUTPUT_DIR=results/strategic_anticipation_flux_r3_${RUN_TAG} \
  python3 scripts/run_strategic_anticipation_suite.py

# Suite 6: 23-cell Core Three-Level GPS Diffusion, Adoption-Share & Endogenous Strategic Adoption Sweep (50 seeds)
SWEEP_N_RUNS=50 SWEEP_WORKERS=10 \
  SWEEP_OUT_DIR=results/third_order_gps_flux_r3_${RUN_TAG} \
  python3 scripts/run_third_order_share_sweep.py

# Choice-set overlap vs. realized concentration probe (N = 1,000, seeds 4242–4244)
julia --project=. scripts/probe_choice_set_overlap.jl
```

For HPC Slurm execution, the exact path-parameterized submission contract is provided in [`arc/submit_flux_r3_arc_20261212.sh`](arc/submit_flux_r3_arc_20261212.sh) and `arc/job_flux_r3_*.sh`.

Add `DRY_RUN=1` to any driver above to verify condition configuration builds without running simulations.

---

## 2. Certified Verification Manifests & Replay Checks

All certified Round 3 summary tables, provenance records, SHA-256 source/output digests, cross-architecture seed-replay results, choice-set probe tables, and third-order sweep outputs are archived under [`manifests/r3_20261213_v2/`](manifests/r3_20261213_v2/):

- `VERIFICATION_MANIFEST.md` — verbatim human-readable summary of all 8 verification gates from the certified monorepo audit (`9,750` unique paired markets across 6 core 50-seed suites).
- `r3_numbers_registry.json` — single-source machine-readable registry of every certified 50-seed headline, robustness, strategic, and Core Suite #6 statistic.
- `results_r3_arc_manifest.json` — SHA-256 cryptographic hashes of all 93 raw CSVs (all 6 core suites + 50 baseline ledgers) and 49 generated manuscript exhibits (10 figures + 11 tables).
- `seed_replay_verification.csv` — 88/88 live cross-architecture replay checks (macOS ARM64 vs. ARC Linux x86_64; 66/88 bit-exact, `max |Δsurv| = 0.00e+00`, `max |ΔVC| = 1.11e-16`). Note that `runtime_commit = 82ac982` identifies the canonical development-monorepo commit from which ARC executed; all 17 `src/*.jl` files in standalone `GlimpseABM.jl` are SHA-256 byte-identical to `82ac982`.
- `provenance_validation.csv` — 72/72 ARC provenance lock checks (`git_commit = 82ac982`, `git_code_dirty = false`).
- `table7_third_order_gps.csv` & `third_order_gps/` — full 23-cell × 50-seed Core Suite #6 per-run (`1,150` rows), summary, provenance, and 8/8 validation receipts (mirrored under `third_order_share_sweep/` for link stability).
- `choice_set_probe_50seed/` — 50-seed paired choice-set overlap & Round-60 entry concentration diagnostic (`seeds 20260426–20260475`, `6,000` sampled pairs/tier on frozen `82ac982`, extending the original 3-seed probe archived in `choice_set_probe/`).
- `layer4_crossed_c8fh/` — 4-cell × 50-seed follow-up crossed Layer 4 opportunity creation × `REAL_NF_C8FH` verification (`200` markets + anchor exact within float64 precision).

To immediately verify the archived Round 3 manifests, regression suite, and choice-set overlap diagnostic inside a **fresh standalone clone** of `GlimpseABM.jl` (no raw `results/` or monorepo `manuscript/` directory required):

```bash
# 1. Verify archived R3 manifests, 72+8 provenance checks, 88/88 replay receipt & SHA-256 digests
python3 scripts/audit_r3_exhibits_and_docx.py --check-manifests

# 2. Run all 3,080 Julia unit, behavioral, placebo, fairness, and NF-isolation tests live
julia --project=. --threads=auto test/runtests.jl

# 3. Run the 3-seed choice-set overlap vs. realized concentration probe live (seeds 4242–4244)
julia --project=. scripts/probe_choice_set_overlap.jl
```

Once full raw simulation outputs have been generated under `results/` (or restored from the raw ARC results archive), run independent cross-architecture live seed replay directly from the repository root (pass `--allow-commit-mismatch` when running from a post-tag documentation commit on `main` whose `src/` is byte-identical to `82ac982`):

```bash
python3 scripts/verify_r3_seed_replay.py --run-tag flux_r3_20261213_v2 --allow-commit-mismatch
```

*(Note: Full figure/table/`.docx` compilation via `build_etp_results_r3_arc.py`, `build_r3_final_docx_report.py`, and full-mode `audit_r3_exhibits_and_docx.py` targets the monorepo manuscript workspace; pass `MANUSCRIPT_DIR=/path/to/manuscript` when executing those exhibit compilers outside the monorepo.)*

---

## 3. Auditing Historical Round 1 & Round 2 Submissions

Do **not** overwrite Round 3 artifacts when auditing earlier rounds; use separate git worktrees:

```bash
# Round 1 (January 2026 submission codebase, archived from commit 6179270)
git worktree add ../glimpse-r1-v1 v1-published-results-2026-01-31

# Round 2 (July 23, 2026 submission codebase, flux_full_20260720_v1)
git worktree add ../glimpse-r2-submitted v2-r2-submitted-2026-07-23
```

Historical Round 2 condition manifests are preserved untouched in [`manifests/r2_20260720_v1/`](manifests/r2_20260720_v1/), and the historical July 23 supplementary appendix document is retained in [`docs/supplementary_appendices.docx`](docs/supplementary_appendices.docx) for archival continuity.

---

## 4. Design Membership & Inference Rules

- For the main causal survival battery (`expanded` preset), always filter `design == "fixed_mixed"` before computing Holm–Bonferroni adjustments (excluding `EMERGENT_ADOPTION_BASELINE`, which has `design == "emergent"`). In Round 3 (`flux_r3_20261213_v2`), the 86 fixed-tier conditions contain two bit-identical saturation-verification probes (`DOSE_S1_FRONTIER_2X`, `DOSE_S1_FRONTIER_MAXX`) deduplicated from the family, giving a unique Holm family size of **84** (`79 / 84` Holm-significantly negative; historical Round 2 July 20 had `82` fixed / `80` unique prior to adding the 4 Round 3 AI-error/noise ablations).
- Terminal wealth (`net_worth`) uses `wealth_valuation = "zero_recovery_at_exit"` (unsettled in-flight investments have zero recovery upon firm failure); legacy `historical_book_*` columns are retained separately for comparison.
- Founder columns `terminal_innovativeness`, `terminal_competence`, and `terminal_ai_trust` are learned end-state traits and must not be used as baseline pre-treatment covariates.
