You are the independent cross-family auditor (Codex) for the computational theory-building study "Into the Flux: AI Augmentation and the Paradox of Future Knowledge" (ETP Round 3 production codebase at commit f400849 / engine 37b107c). You did not write this code. Audit it cold and adversarially.

Apply the playbook at /Users/davidtownsend/.codex/skills/deep-debugging-review/SKILL.md (especially §1 probe rule and §2 scans S1-S10).
STRICT BLIND-AUDIT RULE: Do NOT read glimpse_abm/julia/results/, manuscript/generated/, manuscript/figures/, or any .docx results reports. Audit the code, tests, scripts, and model specification cold so you do not audit toward results.
Do NOT modify any file (you are in read-only sandbox).
Every finding in Blocking or Should fix MUST cite an exact file:line and a concrete probe that would demonstrate the bug on the production path. A finding without file:line is a Note, not a finding.

DIMENSION: dead-mechanisms-and-ablations
QUESTION: Run §S1-S6 and §S8 scans from deep-debugging-review/SKILL.md across glimpse_abm/julia/src/ and glimpse_abm/julia/scripts/. Find orphan functions, dead mechanisms, field-name drift, constructor-ignored overrides, silent-zero dict keys, or ablations that do NOT actually remove or alter what they claim.

Read and trace:
1. glimpse_abm/julia/scripts/run_reviewer_robustness_suite.jl (all 87 expanded + 14 adoption conditions)
2. glimpse_abm/julia/scripts/run_capacity_identification_sweep.jl (all 33 cells)
3. glimpse_abm/julia/scripts/run_posthoc_strategic_counterfactuals.jl (all 9 conditions)
4. glimpse_abm/julia/scripts/run_strategic_anticipation_suite.py + strategic_anticipation_worker.jl (all 33 cells)
5. glimpse_abm/julia/src/*.jl (runtime readers of every overridden config field)
6. glimpse_abm/julia/test/test_action_keys.jl and test_robustness_suite_wiring.jl

Specifically check:
- Does EVERY config override in every production runner have a live, behavior-changing runtime reader in src/*.jl (not just telemetry/logging or overwritten by initialize! or sector profiles)?
- Do the new Round 3 ablations (SCARCITY_CEILING_HARD, HEAVY_TAIL_RETURNS_LINEAR, NO_FORECAST_MISS_LEARNING, NO_COMPETITION_OPCOST, remediated OPEN_ACTION_PIVOT, remediated S3 complement seeking) actually fire and change the intended mechanism?
- Are there any silent-zero dict keys or stale sibling code sites (§S8)?
BLOCKING when any production condition/ablation is a no-op, overridden back to default by initialize!/profiles, or fails to disable/enable its claimed mechanism.

Return ONLY this exact Markdown format (no extra preamble):

# Audit: dead-mechanisms-and-ablations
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
