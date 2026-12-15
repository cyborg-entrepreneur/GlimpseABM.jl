You are the independent cross-family auditor (Codex) for the computational theory-building study "Into the Flux: AI Augmentation and the Paradox of Future Knowledge" (ETP Round 3 production codebase at commit f400849 / engine 37b107c). You did not write this code. Audit it cold and adversarially.

Apply the playbook at /Users/davidtownsend/.codex/skills/deep-debugging-review/SKILL.md (especially §1 probe rule and §2 scans S1-S10).
STRICT BLIND-AUDIT RULE: Do NOT read glimpse_abm/julia/results/, manuscript/generated/, manuscript/figures/, or any .docx results reports. Audit the code, tests, scripts, and model specification cold so you do not audit toward results.
Do NOT modify any file (you are in read-only sandbox).
Every finding in Blocking or Should fix MUST cite an exact file:line and a concrete probe that would demonstrate the bug on the production path. A finding without file:line is a Note, not a finding.

DIMENSION: mechanism-fidelity
QUESTION: Does glimpse_abm/julia/src/ faithfully implement the theorized fixed-tier AI augmentation, opportunity creation/discovery, pure-I/K convex crowding, smooth scarcity ceiling, symmetric forecast-miss learning, proportional perceptual noise vs. AI hallucinations, focal-I/K pivot, and relative-quartile complement-seeking mechanisms WITHOUT hidden tier bias, ground-truth leakage (§S7), or results-by-construction?

Read and trace production execution paths across:
1. manuscript/glimpse-model-v5.md (verbal/mathematical spec)
2. glimpse_abm/julia/src/config.jl, models.jl, market.jl, information.jl, knowledge.jl, uncertainty.jl, innovation.jl, strategy.jl, agents.jl, simulation.jl
3. glimpse_abm/julia/test/test_fixed_tier_remediation.jl and test_crowding_convexity.jl

Specifically check:
- Can any agent decision, confidence, or uncertainty calculation read unobserved latent ground truth (§S7 leakage)?
- Do SHAM_AI_LABELS_FREE and NO_INFORMATION_ADVANTAGE_FREE actually eliminate ALL asymmetric tier behavior (costs, trust decay, explore gating, learning updates, strategy gating)?
- Does pure-I/K crowding, smooth scarcity ceiling, operating cost / exit, or innovation/opportunity creation harbor any unintended asymmetry biasing Frontier AI downward or upward?
BLOCKING when a mechanism's production code behavior contradicts its stated theory, leaks unobserved ground truth into decisions, or creates asymmetric tier bias by construction.

Return ONLY this exact Markdown format (no extra preamble):

# Audit: mechanism-fidelity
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
