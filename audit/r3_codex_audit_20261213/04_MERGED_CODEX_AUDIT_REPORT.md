# Merged Cross-Family Codex Audit Report — Into the Flux (Round 3)

- **Audited commit:** `f400849` (engine `src/` identical to ARC run commit `37b107c`)
- **Auditor:** OpenAI Codex CLI `0.177.3` (`gpt-6-astra`, `reasoning_effort = xhigh`, `-s read-only`, blind to `results/`, `manuscript/generated/`, `manuscript/figures/`, and `.docx` reports)
- **Playbook:** `audit-protocol.md` + `deep-debugging-review/SKILL.md` (§1 probe rule, §2 S1–S10 scans)
- **Date:** 2026-12-13

## Dimension Summary

| Dimension | Blocking | Should Fix | Raw Report |
|---|---:|---:|---|
| `numerical-rng-and-determinism` | **0** | 2 | `numerical-rng-and-determinism.md` |
| `strategic-layer-symmetry` | **3** | 0 | `strategic-layer-symmetry.md` |
| `dead-mechanisms-and-ablations` | **2** | 2 | `dead-mechanisms-and-ablations.md` |
| `mechanism-fidelity` | **3** | 2 | `mechanism-fidelity.md` |
| `reproducibility-and-stats` | **12** | 3 | `reproducibility-and-stats.md` |
| **Total (deduplicated across dims)** | **19 unique** (`DCAW` flagged in 2 dims) | **9** | — |

---

## Executive Triage (Verified Against Live Code & Real 50-Seed ARC Data)

### Tier 1 — True Engine / Experimental-Design Blockers (Material to Specific Conditions)

1. **`[src/agents.jl:3576, 4509]` — `DCAW` reads live `opp.total_invested` instead of start-of-round `TS_ROUND_START_LOAD`** *(flagged independently in BOTH `strategic-layer-symmetry` and `dead-mechanisms-and-ablations`)*
   - **Real impact:** Directly affects `REAL_NF_DCAW1`, `BASE_NF_DCAW1`, and `CAPACITY_AWARE_SELECTION` (`DCAW=1.0`), allowing later founders in the same round to observe earlier founders' same-round commitments. Does **not** affect `BASELINE`, `C0`, `C1`, `C8`, `C8FH`, `U05–U15`, `C5`, or `C3`.
   - **Fix:** When `DECISION_CROWDING_AVERSION_WEIGHT > 0` and `!SEQUENTIAL_DECISIONS_ENABLED` (or always for start-of-round $I/K$ aversion), read `TS_ROUND_START_LOAD` (snapshot taken at start of round) instead of live `opp.total_invested`.
   - **Re-run scope if fixed:** Only `DCAW1` cells (~10 min on ARC) + `CAPACITY_AWARE_SELECTION` (~5 min).

2. **`[src/agents.jl:4140]` — `ts_private_reach` calls `opportunity_signal_strength(opp)` which reads live `opp.total_invested` at `market.jl:793`** *(strategic-layer-symmetry)*
   - **Real impact:** Introduces a tiny same-round leak (`0.012537` vs `0.012274` in Codex's 8-founder probe) into aged private-opportunity forecasts in all strategic cells (`C8`, `C8FH`, `U05–U15`, `C5`, `C3`).
   - **Fix:** Pass `total_invested_override = get(cfg.TS_ROUND_START_LOAD, opp.id, 0.0)` into `opportunity_signal_strength` (or compute start-of-round signal strength from `TS_ROUND_START_LOAD`).
   - **Re-run scope if fixed:** `flux_r3_strat` only (**~1.9 hr** on ARC, combining fixes #1 and #2 together!).

3. **`[scripts/run_posthoc_strategic_counterfactuals.jl:138]` — Four post hoc targeting treatments retain `SEQUENTIAL_DECISIONS_ENABLED=true` while matched against simultaneous `POSTHOC_BASELINE` (`false`)** *(dead-mechanisms-and-ablations)*
   - **Real impact (VERIFIED ON REAL 50-SEED ARC DATA):** In our actual ARC output, `SEQUENTIAL_SIGNAL_BASELINE` vs `POSTHOC_BASELINE` is **`-5.440 pp`**! That means **5.44 pp of the reported `-7.632 pp` effect** for `WEAK_AGENT_TARGETING_ENDOGENOUS` (and 5.44 pp of `WEAK_TARGETING_LOW/HIGH` & `STRONG_TARGETING_PLACEBO`) was the unmatched sequential-protocol confound!
   - **Fix:** Either (a) compare all four targeting treatments against `SEQUENTIAL_SIGNAL_BASELINE` (which is already present in the 50-seed data and matches `SEQUENTIAL_DECISIONS_ENABLED=true`!), OR (b) explicitly set `config.SEQUENTIAL_DECISIONS_ENABLED = false` in `weak_targeting!()` and `weak_agent_targeting!()` and re-run `flux_r3_posthoc` (**59 min** on ARC). Option (a) requires zero re-run and Option (b) tests simultaneous targeting cleanly in 59 min.

4. **`[src/uncertainty.jl:2578]` — `NO_INFORMATION_ADVANTAGE_FREE` retains tier-label routing in `perceive_uncertainty` novelty perception** *(mechanism-fidelity)*
   - **Real impact (VERIFIED ON REAL 50-SEED ARC DATA):** This is the **exact line** responsible for the small `-0.61pp` (`p_holm = 1.0`, n.s.) residual in `NO_INFORMATION_ADVANTAGE_FREE`! When all tiers have identical `info_quality`/`info_breadth`, `uncertainty.jl:2578` still looked up per-tier `combo_map[ai_level]`/`reuse_map[ai_level]`, causing a slight label-dependent shift (`0.42` vs `0.62` novelty perception).
   - **Fix:** Gate tier-specific novelty driver lookup on `tier_has_info_advantage` (matching our Issue #6 explore & trust gates), making `NO_INFORMATION_ADVANTAGE_FREE` a **100% strict mechanical 0.00pp zero** just like `SHAM_AI_LABELS_FREE`.
   - **Re-run scope if fixed:** Only `NO_INFORMATION_ADVANTAGE_FREE` (does not alter `BASELINE` or any non-placebo condition where tiers have distinct `info_quality`).

---

### Tier 2 — Zero-Rerun Statistical, Audit & Pipeline Fixes (Fix Immediately Locally — ZERO ARC Re-Runs Needed!)

Every one of these is a real code-level defect in analysis/verification scripts that can be fixed cleanly locally in minutes without re-running a single simulation:

5. **`[scripts/estimate_outcome_ates.py:64]` — Silent Gaussian fallback when SciPy is absent (CONFIRMED HIT ON ARC!)**
   - **Real impact on our 50-seed ARC data:** ARC Python 3.9 lacked SciPy, so `ates_BASELINE.csv` used Gaussian `z` instead of Student-$t$ (`df=49`). Checked all 60 rows: **1 row flipped at $\alpha=0.05$**: `max_realized_multiple` for `basic` went from `p_z = 0.0488` to true `p_t = 0.0544` (none of the Frontier Table 2 headline p-values changed).
   - **Fix:** Replace the Gaussian fallback with the exact pure-Python regularized incomplete beta Student-$t$ function (`< 1e-12` vs SciPy) and recompute `ates_BASELINE.csv` cleanly from the persisted `BASELINE` panel!

6. **`[scripts/run_reviewer_robustness_suite.jl:2939]` — `baseline_permutation_placebo()` shuffles across markets instead of within-market sign flips**
   - **Fix:** Replace pooled shuffle with exact within-market paired sign-flip permutation (`rng` flips sign of each market's `d_r = prem_r - none_r`).

7. **`[scripts/build_etp_results_r3_arc.py:187, 309, 393, 1140, 1547, 1589]` — 6 exhibit/manifest hardening fixes (verified none altered our actual 50-seed numbers, since `sd_te_pp > 0` for all 86 rows, `200/200` ledger groups present, `50/50` markets complete in `ates`):**
   - Guard `t_pvalue` when `mean == 0 && sd == 0` → `stat = 0.0, p = 1.0`, and label `mean == 0` as `"Zero"` (not `"Negative"`).
   - Add the two adoption paired-effect CSVs (`reviewer_suite_paired_treatment_effects.csv`, `reviewer_suite_paired_outcome_effects.csv`) to `SOURCE_FILES` so `WEALTH_SCALED_COMPUTE` is inside the SHA-256 boundary.
   - Use `how="left"` on `topq` merge in `load_ledger()`.
   - Compute Frontier mean directly from matched Frontier observations in Table 2 (or assert `n_runs == 50` on both).
   - Require non-empty exact check counts in `validate_inputs()` (`provenance == 58`, `seed_replay == 80`, etc.).
   - Exclude `VERIFICATION_MANIFEST.md` from `write_source_manifest()` `generated_outputs` so re-running the audit is idempotent!

8. **`[scripts/audit_r3_exhibits_and_docx.py:74, 160]` — Audit completeness fixes:**
   - Assert non-empty `sources` (`>= 87`) and `generated_outputs` (`>= 40`), assert every validation CSV has `100% pass` and `len(replay) == 80` with `(replay["status"] == "pass").all()`.
   - Audit **every** p-value column (`p(P-N)`, `p(P-A)`, `p(NW)`, `p(VC)`, Holm `p`) and **full** CI strings across both `.docx` and Markdown tables.

9. **`[scripts/analyze_strategic_anticipation_results.py:188]`, `[scripts/analyze_arc_pure_ik_results.py:244]`, `[arc/job_flux_r3_postrun_analysis_20261212.sh:68]` — Hardening:**
   - Verify 1-to-1 `(run_idx, seed)` mapping and `np.isfinite()` (not just `notna()`) in strategic validation (verified 1-to-1 and 0 `Inf` on our real ARC data).
   - Assert `set(cap_raw["cell"]) == set(cap_manifest["cell"])` in capacity validation (verified `33 == 33` on our real ARC data).
   - Lock all scientific env vars (`NICHE_SIGMA`, `NICHE_MODERATE_SIGMA`, `NICHE_OPS`, `DERIVED_GATE`, `HEAVY_TAIL_RETURNS`, `OPTION_B_TAIL`) in `job_flux_r3_postrun_analysis_20261212.sh` (verified all at exact canonical defaults on our real ARC data).

---

### Tier 3 — Architectural / Theoretical Design Review Items (Discuss Before Changing — Would Alter Canonical Engine Semantics)

10. **`[src/uncertainty.jl:2308]` — Environmental ignorance prior blends global knowledge coverage (`uncertainty.jl:1152`)** *(mechanism-fidelity)*
    - **Assessment:** This is the original GLIMPSE macro-environment prior (symmetric across ALL four tiers — every founder sees the exact same macro environment prior, just as in standard Knightian macro-environment framing; it is NOT tier-biased). Removing or localizing it would change the baseline model dynamics across all 87 conditions. **Recommend documenting explicitly as a shared macro-environmental benchmark prior** rather than changing baseline behavior mid-R3 (or testing as a sensitivity ablation if desired).

11. **`[src/innovation.jl:299, 345]` — Combination reuse (7% base probability) samples historical market-wide innovation signatures regardless of private accessibility, and overwrites `combination_signature`** *(mechanism-fidelity)*
    - **Assessment:** Reuse represents *imitation of observable public/market-wide prior innovations* (symmetric across all tiers: `effective_reuse_prob = 0.07` for all tiers), so drawing from `combination_tracker` is theoretically defensible as market-wide imitation, **HOWEVER** line `345` (`innovation.combination_signature = reuse_signature` after truncating to `n_components`) is a clean bookkeeping bug (`3` components stamped with a `5`-component signature). Filtering reuse signatures to `length(component_ids) == n_components` (or recomputing signature from `selected_knowledge`) is a clean bug fix; restricting reuse to accessible knowledge is a theoretical choice to decide carefully.

12. **`[src/agents.jl:4373]` — SB strategic ranking uses `early_signals` from `simulation.jl:925`** *(strategic-layer-symmetry)*
    - **Assessment:** **DISPUTED / INTENTIONAL BY DESIGN.** SB literally stands for *Submitted Sequential Base* (`SEQUENTIAL_DECISIONS_ENABLED = true`), where late movers observe early-mover social-proof signals (`SOCIAL_PROOF_WEIGHT = 0.25`). The simultaneous zero-peeking design is **NF** (`REAL_NF_*` / `BASE_NF_*`), not SB! Documenting this distinction explicitly resolves it cleanly.

---

### Tier 4 — Clean `Should Fix` Items (Low-Risk Defensive Hygiene)
- `[src/agents.jl:4755]`: Max-shift softmax `exp((u - u_max)/temp)` so extreme temperatures (`T=0.001`) never overflow `Inf/NaN`.
- `[src/agents.jl:623]` & `[src/knowledge.jl:398]`: Sort Dict/Set keys before RNG indexing for container-layout invariance.
- `[src/strategy.jl:505]`: Guard all-tied confidence in S3 relative complement targeting (require strict variation `conf_max > conf_min` before activating `c <= conf_q25`).
- `[scripts/estimate_outcome_ates.py:85]`: Restrict `mean_realized_multiple` conditional summary to founders with `n_investments > 0` (currently retains 0s for non-investors).
- `[test/test_fixed_survival_reporting.py:9]`: Point regression tests at `build_etp_results_r3_arc.py` as well as `v11`.
- `[src/simulation.jl:559]`: Document (or separate) that `NO_FORECAST_MISS_LEARNING` toggles both knowledge & domain-trust disconfirmation penalties.
- `[src/config.jl:1888]`: Note unused legacy `venture_baseline_2024` scalar override (not used by any production suite).
- `manuscript/glimpse-model-v5.md`: Sync lines 106, 122, and 141 to match Round 3 pure-$I/K$, proportional noise, and operating-bill exit mechanics.


---

## Post-Remediation Re-Audit & Final Certification (2026-12-13)

All Tier 1 engine/design blockers, Tier 2 statistical/audit/verification blockers, Tier 4 `Should Fix` items, and deeper simultaneous-NF isolation edge cases discovered during re-audit were fixed with failing-to-passing probes and permanent regression tests (**3,080/3,080** Julia `Pkg.test()` + **16/16** Python `unittest` = **3,096/3,096 PASS**).

### Final Blind Cross-Family Codex Certification (`gpt-6-astra`, `xhigh`, `-s read-only`)

| Dimension | Initial Audit | Final Certified Re-Audit | Certification Artifact |
|---|---:|---:|---|
| `numerical-rng-and-determinism` | 0 Blocking | **PASS (0 Blocking)** | `r3_codex_audit_20261213/numerical-rng-and-determinism.md` |
| `dead-mechanisms-and-ablations` | 2 Blocking | **PASS (0 Blocking)** | `r3_codex_reaudit_20261213/dead-mechanisms-and-ablations.md` |
| `mechanism-fidelity` | 3 Blocking | **PASS (0 Blocking)** | `r3_codex_reaudit_20261213/mechanism-fidelity.md` |
| `reproducibility-and-stats` | 12 Blocking | **PASS (0 Blocking)** | `r3_codex_reaudit_20261213/final_reproducibility-and-stats.md` |
| `strategic-layer-symmetry` | 3 Blocking | **PASS (0 Blocking)** | `r3_codex_reaudit_20261213/signoff_innovation_isolation.md` |
| **Total** | **19 unique Blocking** | **0 Blocking (5/5 PASS)** | — |

### Dispositions of Documented Architectural Boundaries (Non-Blocking)
- **`SB` `early_signals` (`agents.jl:4373`):** Intentional sequential protocol (`SEQUENTIAL_DECISIONS_ENABLED=true`, `SOCIAL_PROOF_WEIGHT=0.25`); simultaneous zero-peeking benchmark is `NF` (`SEQUENTIAL_DECISIONS_ENABLED=false`, `SOCIAL_PROOF_WEIGHT=0.0`), now certified 100% isolated across `DCAW`, `ts_private_reach`, private discovery, pivot load (including culled active investments), perception signal, mid-round pivot disconfirmation, and innovation reuse lookback.
- **Shared macro ignorance prior (`uncertainty.jl:2308`) & 7% market-wide combination reuse (`innovation.jl:322`):** Tier-symmetric canonical GLIMPSE primitives, retained and explicitly documented.
