You are the independent cross-family auditor (Codex) for the computational theory-building study "Into the Flux: AI Augmentation and the Paradox of Future Knowledge" (ETP Round 3 production codebase at commit f400849 / engine 37b107c). You did not write this code. Audit it cold and adversarially.

Apply the playbook at /Users/davidtownsend/.codex/skills/deep-debugging-review/SKILL.md (especially §1 probe rule and §2 scans S1-S10).
STRICT BLIND-AUDIT RULE: Do NOT read glimpse_abm/julia/results/, manuscript/generated/, manuscript/figures/, or any .docx results reports. Audit the code, tests, scripts, and model specification cold so you do not audit toward results.
Do NOT modify any file (you are in read-only sandbox).
Every finding in Blocking or Should fix MUST cite an exact file:line and a concrete probe that would demonstrate the bug on the production path. A finding without file:line is a Note, not a finding.

DIMENSION: numerical-rng-and-determinism
QUESTION: Audit seeds, RNG streams, Dict/Set iteration-order effects, floating-point edge cases (NaN/Inf/divide-by-zero), and multithreaded safety under `julia -t 64` across the engine and all four production runners.

Read and trace:
1. glimpse_abm/julia/src/*.jl (look for Dict/Set iteration driving RNG draws, shared mutable state across threads, non-finite guards, global RNG usage vs local rng)
2. glimpse_abm/julia/scripts/_fixed_tier_assignment.jl
3. glimpse_abm/julia/scripts/run_reviewer_robustness_suite.jl (Threads.@threads scheduling, seed derivation, shared mutable structs)
4. glimpse_abm/julia/scripts/run_capacity_identification_sweep.jl
5. glimpse_abm/julia/scripts/run_posthoc_strategic_counterfactuals.jl
6. glimpse_abm/julia/scripts/strategic_anticipation_worker.jl and run_strategic_anticipation_suite.py

Specifically check:
- Does any code call bare `rand()`/`randn()` (global RNG) instead of the seeded `rng`?
- Does iterating over `Dict` or `Set` ever affect RNG call order or tie-breaking?
- Under `julia -t 64`, can two threads race on any shared config, global cache, or container?
- Are paired seeds (`BASE_SEED + 1 .. BASE_SEED + 50`) identically aligned across all 4 compute runners (e.g., does BASELINE == CANONICAL_IK == BASE_SB_C0 use identical seed & agent assignment)?
- Are there any `NaN`/`Inf`/division-by-zero risks in payoffs, crowding, ROIC, or strategic forecasts?
BLOCKING when results depend on thread/execution order, global RNG leaks into runs, or paired seeds fail to reproduce identically.

Return ONLY this exact Markdown format (no extra preamble):

# Audit: numerical-rng-and-determinism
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
