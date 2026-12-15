# Audit Remediation & Evolution Log (Round 2 → Certified Round 3)

This log documents every verified code remediation from the July 23, 2026 Round 2 submission (`v2-r2-submitted-2026-07-23`, commit `8215a12`) through the certified December 2026 Round 3 release (`v3-r3-certified-2026-12-13`, `src/` byte-identical to canonical commit `82ac982`). Historical manifests (`manifests/r2_20260720_v1/`) and archival tags (`v1-published-results-2026-01-31`, `v2-r2-submitted-2026-07-23`) remain untouched for independent editorial auditing.

---

## Phase A — September 2026 Audit Corrections (Integrated Into `82ac982`)

1. **Outcome attribution:** Investment maturities explicitly pass `source_action = "invest"` so only innovation outcomes update `innovativeness` (`src/agents.jl`, `src/simulation.jl`, `test/test_outcome_action_attribution.jl`).
2. **Exit valuation:** Unsettled investments carry zero terminal recovery upon firm exit (`wealth_valuation = "zero_recovery_at_exit"`), while legacy `historical_book_*` columns remain explicitly labeled (`test/test_venture_export_semantics.jl`, `test/test_ate_panel_semantics.py`).
3. **Evidence cache invalidation:** Recording new forecast disconfirmation evidence invalidates `_ai_signal_stats_cache` even when the fixed-length rolling buffer replaces an older record (`src/uncertainty.jl`, `test/test_pivot_signal_cache.jl`).
4. **Operating-cost shortfall exit:** Unaffordable monthly operating bills trigger immediate `operating_cost_failure` exit before subscriptions, maturities, and decisions, releasing pending investment capacity cleanly (`src/simulation.jl`, `test/test_operating_cost_exit.jl`).
5. **Nested configuration validation:** Unknown fields inside typed nested override structures raise explicit errors (`src/config.jl`, `test/test_nested_config_validation.jl`).
6. **Trait column naming:** End-state learned traits are exported as `terminal_innovativeness`, `terminal_competence`, and `terminal_ai_trust`.
7. **Statistical family membership:** `design == "fixed_mixed"` is strictly enforced prior to Holm–Bonferroni multiple-testing adjustment (`test/test_fixed_survival_reporting.py`).
8. **Explicit reproduction documentation:** `REPRODUCING.md` documents exact environment variables rather than driver defaults.

---

## Phase B — December 2026 Fixed-Tier Fairness Remediation (Issues #1–#6, Commit `3e9d306`)

1. **Proportional perceptual noise vs. AI-specific hallucinations:** Cleanly separated baseline estimation noise from AI hallucination errors and added dedicated AI-only error ablations (`src/information.jl`, `test/test_fixed_tier_remediation.jl`).
2. **Symmetric human-learning & disconfirmation updates + placebo purity:** Equalized forecast-miss disconfirmation updates across all tiers (including `none`) and gated AI trust decay on `tier_iq > none_iq`, yielding bit-identical zero placebos (`SHAM_AI_LABELS_FREE == NO_INFORMATION_ADVANTAGE_FREE == 0.000 pp`, Holm *p* = 1.000) and cleanly zeroing `NO_CROWDING` (`-0.01 pp`).
3. **Live complement-seeking (`S3`) & focal-opportunity `I/K` pivot:** Calibrated `S3` complement-seeking to an observable choice-set relative threshold, wired strategy modifiers into `calculate_investment_utility`, and anchored mid-venture `open_action_pivot` to the focal opportunity's `I/K` load (`src/strategy.jl`, `src/open_action.jl`, `src/agents.jl`).
4. **Base-sector mapping & `[0, 1]` clamp:** Fixed innovation/domain base-sector mapping and probability bounds.
5. **Holm deduplication:** Excluded two bit-identical saturation-verification probes (`DOSE_S1_FRONTIER_2X`, `DOSE_S1_FRONTIER_MAXX`) from the unique 80-contrast fixed-tier Holm family.

---

## Phase C — Audited Strategic-Anticipation Layer (Commit `7b42300`)

Implemented an audited, symmetric tool-symmetry strategic-anticipation module (`src/strategy.jl`, `scripts/run_strategic_anticipation_suite.py`, `test/test_tool_symmetry_strategic.jl`) featuring:
- Strict start-of-round observable crowding load (`I_0`) with zero same-round peeking in simultaneous (`NF`) benchmarks;
- Both unilateral Frontier-only diagnostics (`REAL_NF_DIAG_C3_FRONTIER_ONLY`) and fully symmetric cross-tier benchmarks (`REAL_NF_C8`, `C8F`, `C8FH` with Poisson Cognitive Hierarchy $\tau = 1.5$, continuously capability-scaled depth uplifts `U05/U10/U15`, online scale-calibrated forecasts `C8K`, and zero-fee `*_FREE` controls);
- Empirical forecast-validity telemetry (`corr(anticipated, realized)`).

---

## Phase D — Independent Blind Cross-Family Codex Audit & Remediation (Commit `82ac982`)

Before executing the final 50-seed ARC production run, we commissioned an independent cross-family code audit (OpenAI Codex CLI `gpt-6-astra`, read-only sandbox, blind to all simulation outputs and manuscript prose) across five risk dimensions:
1. Mechanism fidelity,
2. Dead mechanisms and ablations,
3. Strategic-layer symmetry and peeking,
4. Numerical stability, RNG, and determinism,
5. Reproducibility and statistical reporting.

All raw prompts, initial reports (identifying 19 unique blocking defects plus 6 deeper simultaneous-isolation edge cases across NF snapshot isolation, post-hoc baseline matching, exact pure-Python Student-*t* fallback, conditional realized-multiple denominator exclusion, and provenance verification), intermediate re-audits, and final **`0 Blocking` (5/5 PASS)** sign-off reports are archived verbatim in:
- [`audit/README.md`](audit/README.md) *(chronological reading guide + transparent accounting of the 4 residual non-blocking `Should Fix` items `S1–S4` and auditor memory-index blinding caveat on `mechanism-fidelity.md`)*
- [`audit/r3_codex_audit_20261213/`](audit/r3_codex_audit_20261213/)
- [`audit/r3_codex_reaudit_20261213/`](audit/r3_codex_reaudit_20261213/)

Crucially, none of the Phase A–D remediations undermined or reversed the model's core causal mechanisms; every fix refined magnitude accuracy, placebo purity, simultaneous experimental isolation, control matching, and statistical/audit reliability.

---

## Archival & Byte-Exact Provenance Notes

- **Verbatim Round 1 archive (`v1-published-results-2026-01-31`):** Archived **100% verbatim without scrubbing** from private commit `6179270` so editors can audit the exact January 2026 state, including early January 2026 AI-drafted working memos (`START_HERE.md`, `ICC_ANALYSIS_CORRECTED.md`, `STATISTICAL_IMPLEMENTATION_COMPLETE.md`, `RUN_LEVEL_ANALYSIS_IMPLEMENTATION.md`) and an earlier AMJ draft template (`MANUSCRIPT_STATISTICAL_LANGUAGE.md`).
- **Byte-exact `82ac982` `src/` lock:** All 17 files in `src/` are maintained **100% byte-identical** to canonical production commit `82ac982` so every `src/` SHA-256 hash matches the 50-seed ARC execution identically. Because maintaining strict byte parity takes precedence over post-freeze comment edits, `src/GlimpseABM.jl:11` retains the original `Rady, R.` docstring citation from `82ac982` (corrected to `Rady, J.` in `README.md` and `Project.toml`), and inline comments in `src/` referencing Round 2 editorial specifications are intentionally left unedited rather than scrubbed.
