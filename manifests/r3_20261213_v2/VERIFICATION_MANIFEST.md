# Round 3 End-to-End Verification & Anti-Fabrication Receipt

- **Production Run Tag:** `flux_r3_20261213_v2`
- **Canonical Git Commit:** `82ac9826ec6ec2b69d9717e78d4e0bfae4b745bf` (`git_code_dirty = false` across all 5 ARC suites)
- **Total Simulation Scale:** `8,800` paired markets (`8,800,000` founder histories)

## 1. Automated Verification Gates Executed by This Audit (100% PASS)

| Gate | Scope | Result | Key Evidence |
|---|---|---:|---|
| ARC Provenance Lock | 5 suites (`provenance_validation.csv`) | **72 / 72 PASS** | All 5 `run_provenance.csv` commit/clean/parameter locks verified |
| All 6 Production Validation CSVs | Provenance, core, performativity, posthoc, strategic, replay | **242 / 242 PASS** | Zero failed checks across all 6 validation gates |
| Cross-Suite Canonical Identity | 3 separate ARC jobs/nodes | **3 / 3 EXACT** | `BASELINE == CANONICAL_IK == BASE_SB_C0 == -15.256 pp` |
| Independent Seed-Replay Audit | 5 suites × 10 conditions × 4 tiers | **88 / 88 PASS** | `runtime_commit == 82ac982`, `git_code_dirty=false`, `max |Δsurv| = 0.00e+00`, `max |Δwealth| = 1.40e-09`, `max |ΔVC| = 1.11e-16` |
| SHA-256 Source Integrity | Raw ARC CSVs + 50 baseline ledgers | **89 / 89 EXACT** | Verified against `results_r3_arc_manifest.json` |
| SHA-256 Output Integrity | 9 figures (PNG+PDF+JSON) + 10 tables | **44 / 44 EXACT** | Verified against `results_r3_arc_manifest.json` |
| Markdown Tables Audit | 10 tables token scan + Table 6 & Table A2 cell-for-cell | **1722 cells clean; 66 rows exact** | Zero NaN/inf/None across all 10 tables; unique exact row/CI/p match on Table 6 (33 rows) & Table A2 (33 rows) |
| Final Word Report Audit | `.docx` prose + Tables 2 & 3 cell-for-cell | **447 data cells exact, 0 errors** | Unique exact row/value/CI/p match vs raw 50-seed ARC CSVs (588 total cells token-clean) |

## 2. Headline Numbers Locked to `flux_r3_20261213_v2`

- **Canonical baseline Frontier − No AI survival:** `-15.26 pp` (95% CI `[-18.10, -12.41]`)
- **Placebos & no-crowding zeros:** `SHAM_AI_LABELS_FREE = -0.40 pp`, `NO_INFORMATION_ADVANTAGE_FREE = -0.40 pp`, `NO_CROWDING = +0.02 pp`
- **Fixed-tier battery:** `79 / 84` unique conditions Holm-significantly negative (`2` bit-identical saturation probes excluded from Holm family)
- **Capacity grid (3×3×3):** `27 / 27` cells negative (`[-18.12, -14.05] pp`)
- **Strategic-anticipation factorial (33 cells × 50 seeds):** `32 / 33` cells negative Value Capture (only `REAL_NF_DIAG_C3_FRONTIER_ONLY` positive at `+0.048`); primary symmetric benchmark `REAL_NF_C8FH` survival `P−N = -3.68 pp` (`p = 0.0001`), `P−A = -2.61 pp` (`p = 0.0029`), `VC = -0.104`

## 3. Top-Level Cryptographic Checksums (SHA-256)

- `results_r3_arc_manifest.json`: `c3c3c425c032463812f58540951b251349761011ffbccd3a7706b4a24ca354cb`
- `r3_numbers_registry.json`: `670c86d90800cafcd33b8aa0f2dc6d5d5ed938364b43b33782822a73b33da700`
- `Flux - R3 Complete 50-Seed ARC Production & Verification Report 12-14-26.docx`: `9cd187aeed35a26c9c28c2b87cf814522ec141871f769b1fb7a1e33ed0e3846a`

## 4. Independent One-Command Replay Verification

```bash
cd glimpse_abm/julia
python3 scripts/verify_r3_seed_replay.py --run-tag flux_r3_20261213_v2
python3 scripts/audit_r3_exhibits_and_docx.py
```
