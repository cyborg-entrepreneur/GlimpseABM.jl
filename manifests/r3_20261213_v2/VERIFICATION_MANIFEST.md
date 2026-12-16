# Round 3 End-to-End Verification & Anti-Fabrication Receipt

- **Production Run Tag:** `flux_r3_20261213_v2`
- **Canonical Git Commit:** `82ac9826ec6ec2b69d9717e78d4e0bfae4b745bf` (`git_code_dirty = false` across all 6 production suites)
- **Total Simulation Scale:** `9,750` unique paired markets (`9,750,000` founder histories; `9,950` total suite-cell runs including 4×50 cross-suite anchor verifications)

## 1. Automated Verification Gates Executed by This Audit (100% PASS)

| Gate | Scope | Result | Key Evidence |
|---|---|---:|---|
| Provenance & Engine Lock | 5 ARC suites + Core Suite #6 (`provenance_validation.csv` + `third_order_gps_validation.csv`) | **80 / 80 PASS** | All 6 suites lock to canonical `src/` commit `82ac982` (`src_dirty=false`) |
| All 7 Production Validation CSVs | Provenance, core, performativity, posthoc, strategic, third_order_gps, replay | **250 / 250 PASS** | Zero failed checks across all 7 validation gates |
| Cross-Suite Canonical Identity | 4 separate suites/jobs | **4 / 4 EXACT** | `BASELINE == CANONICAL_IK == BASE_SB_C0 == SHARE_REACT_F25 == -15.256 pp` |
| Independent Seed-Replay Audit | 5 ARC suites (88 checks) + 4/4 Core Suite #6 ARC anchors | **88 / 88 + 4 / 4 PASS** | `runtime_commit == 82ac982`, `git_code_dirty=false`, `max |Δsurv| = 0.00e+00`, `max |Δwealth| = 1.40e-09`, `max |ΔVC| = 1.11e-16` |
| SHA-256 Source Integrity | Raw CSVs (all 6 suites) + 50 baseline ledgers | **93 / 93 EXACT** | Verified against `results_r3_arc_manifest.json` |
| SHA-256 Output Integrity | 10 figures (PNG+PDF+JSON) + 11 tables | **49 / 49 EXACT** | Verified against `results_r3_arc_manifest.json` |
| Markdown Tables Audit | 11 tables token scan + Tables 6, 7 & A2 cell-for-cell | **1952 cells clean; 89 rows exact** | Zero NaN/inf/None across all 11 tables; unique exact row/CI/p match on Table 6 (33), Table 7 (23) & Table A2 (33) |
| Final Word Report Audit | `.docx` prose + Tables 2, 3 & 4 cell-for-cell | **630 data cells exact, 0 errors** | Unique exact row/value/CI/p match vs raw 50-seed CSVs (852 total cells token-clean) |

## 2. Headline Numbers Locked to `flux_r3_20261213_v2`

- **Canonical baseline Frontier − No AI survival:** `-15.26 pp` (95% CI `[-18.10, -12.41]`)
- **Placebos & no-crowding zeros:** `SHAM_AI_LABELS_FREE = -0.40 pp`, `NO_INFORMATION_ADVANTAGE_FREE = -0.40 pp`, `NO_CROWDING = +0.02 pp`
- **Fixed-tier battery:** `79 / 84` unique conditions Holm-significantly negative (`2` bit-identical saturation probes excluded from Holm family)
- **Capacity grid (3×3×3):** `27 / 27` cells negative (`[-18.12, -14.05] pp`)
- **Strategic-anticipation factorial (33 cells × 50 seeds):** `32 / 33` cells negative Value Capture (only `REAL_NF_DIAG_C3_FRONTIER_ONLY` positive at `+0.048`); primary symmetric benchmark `REAL_NF_C8FH` survival `P−N = -3.68 pp` (`p = 0.0001`), `P−A = -2.61 pp` (`p = 0.0029`), `VC = -0.104`
- **Core Suite #6 — Three-Level GPS & Adoption (23 cells × 50 seeds):** Symmetric-strategic Frontier share sweep (`2% → 50%`) degrades survival strictly monotonically from `+4.96 pp` (`2%`, `p = 0.0105`) and `+2.66 pp` (`5%`, `p = 0.0473`) through `+1.41` / `-0.72 pp` (n.s.) to `-2.77 pp` (`20%`, `p = 0.0009`) and `-4.99 pp` (`50%`, `NW = $-451k`), with `VC` negative across all 7 shares (`-0.118` to `-0.092`, all `p < 1e-19`); reactive baseline degrades strictly monotonically from `-8.53 pp` (`2%`) to `-18.40 pp` (`50%`); and endogenous strategic adoption self-limits Frontier share to `3.6%` / `2.2%` priced and `6.6%` / `7.2%` even when AI is free.

## 3. Top-Level Cryptographic Checksums (SHA-256)

- `results_r3_arc_manifest.json`: `a60f5f1d608b1dc7f258a3850c8f73cc8b3b611ab12091cc35eb08aa5689ac41`
- `r3_numbers_registry.json`: `7c666805994c585c788b42a47a277d0de6c44bba1d80f3b2749928a0d78077c8`
- `Flux - R3 Complete 50-Seed ARC Production & Verification Report 12-14-26.docx`: `ddbad6f569dc586734139c8d7e2758007571df2744a638c5560230543ebe47fa`

## 4. Independent One-Command Replay Verification

```bash
cd glimpse_abm/julia
python3 scripts/verify_r3_seed_replay.py --run-tag flux_r3_20261213_v2
python3 scripts/audit_r3_exhibits_and_docx.py
```
