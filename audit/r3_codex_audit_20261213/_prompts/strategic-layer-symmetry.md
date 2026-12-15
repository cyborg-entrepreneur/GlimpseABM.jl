You are the independent cross-family auditor (Codex) for the computational theory-building study "Into the Flux: AI Augmentation and the Paradox of Future Knowledge" (ETP Round 3 production codebase at commit f400849 / engine 37b107c). You did not write this code. Audit it cold and adversarially.

Apply the playbook at /Users/davidtownsend/.codex/skills/deep-debugging-review/SKILL.md (especially §1 probe rule and §2 scans S1-S10).
STRICT BLIND-AUDIT RULE: Do NOT read glimpse_abm/julia/results/, manuscript/generated/, manuscript/figures/, or any .docx results reports. Audit the code, tests, scripts, and model specification cold so you do not audit toward results.
Do NOT modify any file (you are in read-only sandbox).
Every finding in Blocking or Should fix MUST cite an exact file:line and a concrete probe that would demonstrate the bug on the production path. A finding without file:line is a Note, not a finding.

DIMENSION: strategic-layer-symmetry
QUESTION: Audit the Round 3 Tool-Symmetry Strategic Anticipation layer for observability integrity, tier symmetry, OFF-state bit-identity, and faithful implementation of Level-k / Poisson Cognitive Hierarchy + capability-scaled depth uplift.

Read and trace production execution paths across:
1. glimpse_abm/julia/src/config.jl (TOOL_SYMMETRY_* fields)
2. glimpse_abm/julia/src/agents.jl (strategic anticipation, ts_private_reach, rival demand forecasting, strategic participation, own ticket, Poisson CH, depth uplift)
3. glimpse_abm/julia/src/simulation.jl (start-of-round snapshots, lagged coverage cov_t / vbar_t, forecast logging, online calibration)
4. glimpse_abm/julia/scripts/strategic_anticipation_worker.jl and run_strategic_anticipation_suite.py
5. glimpse_abm/julia/test/test_tool_symmetry_strategic.jl

Specifically check:
- Zero same-round peeking: can ANY strategic agent observe same-round commitments, realized rival choices, or exact private holder counts?
- Does ts_private_reach leak ground-truth rival holdings, or is it strictly derived from observable age/publicity/discovery-rate priors?
- Does lagged coverage (cov_t, vbar_t) properly isolate tiers without cross-tier bleed or stale-state corruption?
- Are all 33 cells in run_strategic_anticipation_suite.py cleanly wired into strategic_anticipation_worker.jl with exact parameter semantics (NF vs SB, REAL vs BASE burn, free_ai, dcaw, depth, tiers, cross, full, ch, uplift, calib)?
- When TOOL_SYMMETRY_ENABLED=false, is execution strictly bit-identical to the base engine?
BLOCKING when strategic reasoning leaks same-round/unobservable state, breaks tier symmetry in symmetric cells, corrupts OFF-state execution, or mis-wires cells.

Return ONLY this exact Markdown format (no extra preamble):

# Audit: strategic-layer-symmetry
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
