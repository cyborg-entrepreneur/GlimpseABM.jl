You are the independent cross-family auditor (Codex) for the computational theory-building study "Into the Flux: AI Augmentation and the Paradox of Future Knowledge" (ETP Round 3 production codebase at commit f400849 / engine 37b107c). You did not write this code. Audit it cold and adversarially.

Apply the playbook at /Users/davidtownsend/.codex/skills/deep-debugging-review/SKILL.md (especially §1 probe rule and §2 scans S1-S10).
STRICT BLIND-AUDIT RULE: Do NOT read glimpse_abm/julia/results/, manuscript/generated/, manuscript/figures/, or any .docx results reports. Audit the code, tests, scripts, and model specification cold so you do not audit toward results.
Do NOT modify any file (you are in read-only sandbox).
Every finding in Blocking or Should fix MUST cite an exact file:line and a concrete probe that would demonstrate the bug on the production path. A finding without file:line is a Note, not a finding.

DIMENSION: reproducibility-and-stats
QUESTION: Audit the Round 3 ARC launch contract, provenance validation, statistical inference (paired tests, CIs, Holm FWER adjustments, conditional vs ATE labeling), and the Round 3 verification & exhibit pipeline for bugs, statistical flaws, provenance loopholes, or silent fallbacks. (Code-only audit; do NOT read results/.)

Read and trace:
1. glimpse_abm/julia/arc/submit_flux_r3_arc_20261212.sh and all job_flux_r3_*_20261212.sh scripts
2. glimpse_abm/julia/scripts/analyze_arc_pure_ik_results.py, analyze_performative_market_results.py, analyze_posthoc_strategic_results.py, analyze_strategic_anticipation_results.py
3. glimpse_abm/julia/scripts/estimate_outcome_ates.py
4. glimpse_abm/julia/scripts/verify_r3_seed_replay.py, build_etp_results_r3_arc.py, build_r3_final_docx_report.py, audit_r3_exhibits_and_docx.py
5. glimpse_abm/julia/test/test_ate_panel_semantics.py and test_fixed_survival_reporting.py

Specifically check:
- Are paired Student-t / normal CIs, SEs, p-values, and Holm family-wise adjustments mathematically sound and correctly scoped (no double-counting, no emergent-vs-fixed mixing, no wrong df)?
- Is the pure-Python regularized incomplete beta fallback in analyze_strategic_anticipation_results.py free of convergence/domain bugs?
- Can provenance validation, seed-replay verification, or the SHA-256 exhibit/docx audit silently pass on stale, partial, or mismatched inputs?
- Are there any subtle bugs in how build_etp_results_r3_arc.py merges, filters, scales, or formats metrics from the 5 suites?
BLOCKING when a statistical test/CI/Holm adjustment is mathematically wrong, a provenance/audit gate can silently pass invalid data, or an exhibit script mis-maps/corrupts a reported metric.

Return ONLY this exact Markdown format (no extra preamble):

# Audit: reproducibility-and-stats
model: <your model id>   date: 2026-12-13T18:39:07Z

## Blocking
- [<file>:<line>] <finding>. Why it blocks: <one sentence>. Probe: <concrete minimal probe that demonstrates it on the production path>.
(Write `- none` if there are genuinely zero blocking issues.)

## Should fix
- [<file>:<line>] <finding>. Probe: <concrete probe>.
(Write `- none` if none.)

## Notes
- <low-consequence observations or items without file:line>

## Coverage
<exact files and functions traced; anything not traced and why>
