# Audit: mechanism-fidelity
model: gpt-6   date: 2026-12-13T18:39:07Z

## Blocking

- [glimpse_abm/julia/src/uncertainty.jl:2308] **Unobserved knowledge enters agent decisions through the environmental ignorance prior.** The producer reads global knowledge holdings and the complete knowledge inventory at `uncertainty.jl:1152`; `perceive_uncertainty` blends that state into subjective ignorance without an observation channel. Why it blocks: changing knowledge unavailable to the founder changes its uncertainty, confidence, and action utilities before it receives evidence. Probe: initialize one agent with seed 5 and population scaling disabled; hold its four known components, market, RNG, and cached opportunity estimates fixed. Clone the simulation and add one unowned, level-1 knowledge component only to the clone’s global knowledge base. Run `measure_uncertainty_state!`, then native `make_decision!` at round 2. Executed result: perceived ignorance changes from **0.49699960 to 0.50127894**, and investment utility from **0.46996935 to 0.46922191**.

- [glimpse_abm/julia/src/uncertainty.jl:2578] **`NO_INFORMATION_ADVANTAGE_FREE` retains behavioral effects from tier labels.** Novelty perception selects combination, reuse, creation, and adoption statistics by `ai_level` without the informational-advantage gate. The mutator at `scripts/run_reviewer_robustness_suite.jl:589` equalizes information and charges but leaves these label-dependent pathways active. Why it blocks: the placebo can change decisions solely through assigned labels after the stipulated capability differences have been removed. Probe: apply the actual mutator; fix prior actions to one premium innovation and one unaided maintenance action; cache identical opportunity estimates; clone and change only the focal agent’s fixed/current label between `none` and `premium`. Native `make_decision!` produces novelty perceptions **0.41978708 versus 0.61978708** and different innovation utilities. A separate paired native `step!` probe with 16 agents, seed 51, and population scaling disabled first develops a **$900.45 maximum agent-capital difference in round 2**.

- [glimpse_abm/julia/src/innovation.jl:299] **Combination reuse bypasses the founder’s accessible knowledge.** After computing `accessible_knowledge`, the reuse branch retrieves components directly from the global registry and selects them without an accessibility check. Why it blocks: founders can attempt recombinations using components they neither possess nor discover, bypassing the knowledge constraint through which augmentation is theorized to operate. Probe: initialize one unaided agent with seed 9; add five unowned level-1 components and register their combination in market history. Their ordinary discovery probability is zero under `knowledge.jl:411`. Retain the default reuse probability of 0.07, force the innovation action through its action bias, set the agent RNG to `MersenneTwister(4)`, and call native `make_decision!`. Executed result: the innovation attempt uses **three of those inaccessible components**.

## Should fix

- [glimpse_abm/julia/src/innovation.jl:345] **Reuse overwrites the actual combination identity with the sampled historical signature.** `create_innovation` first registers the selected components and computes `is_new_combination`; this assignment then substitutes a potentially different signature without reconciling either field or the tracker. Probe: execute the preceding native innovation fixture. The action contains **three components**, a **five-component signature**, and `is_new_combination=true`; the tracker records the new innovation under the three-component signature. This makes identity and novelty accounting inconsistent.

- [glimpse_abm/julia/src/strategy.jl:505] **Tied high confidence can classify every opportunity as a relative complement target.** Uncertainty variation enables the relative rule at line 491, after which identical confidence values all satisfy `c <= conf_q25`. Probe: enable `complement_seeking` for premium; supply four visible opportunities with cached confidence **0.95** each and uncertainty **[0.1, 0.2, 0.3, 0.4]**; run native `make_decision!`. Executed result: the production complement hook uses target availability **1.0**, although confidence provides no relative distinction and only half the opportunities exceed median uncertainty. Specify and test a tie policy.

## Notes

- The eight-round paired sham-label probe preserved identical capital and novelty trajectories. This supports `SHAM_AI_LABELS_FREE` under the tested default configuration; it does not rescue the separate equal-information control.
- I found no additional direct tier coefficient in the traced pure-I/K crowding, smooth scarcity ceiling, operating-cost surcharge, or focal-I/K pivot paths. The learning tests support symmetric observable forecast-miss exposure and inert hidden hallucination flags.
- The specification has unresolved version drift: `manuscript/glimpse-model-v5.md:106` describes an HHI-blended baseline, while its appendix and current default use pure I/K; line 141 specifies additive latent-return noise rather than current proportional expected-return noise. Line 122 also omits immediate exit for an unpaid operating bill. I used the explicitly requested Round 3 mechanisms when these descriptions conflicted.
- These probes establish implementation defects, not their population-level magnitude or the direction of the Frontier performance effect.

## Coverage

Verified commit `f400849d4a6cb022be4451f3c0c607cdd405434c`; the source tree has no differences from engine `37b107c`. Applied S1–S10 scans and traced:

- `manuscript/glimpse-model-v5.md`: mechanism descriptions and mathematical specification.
- `glimpse_abm/julia/src/config.jl`: capability profiles, placebo/error controls, uncertainty weights, crowding, scarcity, costs, innovation, and strategy settings.
- `glimpse_abm/julia/src/models.jl`: `capacity_crowding_terms`, `realized_return`, `_apply_scarcity_ceiling`, `expected_uncrowded_return`, information and learning structures.
- `glimpse_abm/julia/src/market.jl`: discovery probability, available/perceived opportunity sets, diffusion, niche creation, innovation spawning, and capital-release accounting.
- `glimpse_abm/julia/src/information.jl`: `get_information`, caching, `observable_ai_disconfirmation`, `update_agent_learning!`.
- `glimpse_abm/julia/src/knowledge.jl`: accessible knowledge, discovery, ownership, usage, scarcity, and aggregate knowledge measures.
- `glimpse_abm/julia/src/uncertainty.jl`: action summaries, signal recording, uncertainty measurement, perception, and decision-confidence construction.
- `glimpse_abm/julia/src/innovation.jl`: signature sampling, `attempt_innovation!`, component selection, and `create_innovation`.
- `glimpse_abm/julia/src/strategy.jl`: strategy gating, opportunity adjustments, and complement action shifts.
- `glimpse_abm/julia/src/agents.jl`: fixed-tier selection, four action utilities/executors, `make_decision!`, maturity, forecast learning, pivot review, costs, and survival.
- `glimpse_abm/julia/src/simulation.jl`: initialization, `step!` phase ordering, maturity snapshots, learning, creation, and uncertainty feedback.
- Supporting paths: `glimpse_abm/julia/src/utils.jl`, `glimpse_abm/julia/src/open_action.jl`, and placebo mutators in `glimpse_abm/julia/scripts/run_reviewer_robustness_suite.jl`.

Executed both requested test files: **38/38 assertions passed**. Also passed `test_action_keys.jl`, `test_sham_ai_placebo.jl`, `test_observable_ai_disconfirmation_regression.jl`, `test_strategy_ladder.jl`, `test_open_action_space.jl`, and `test_private_discovery.jl`, all under `glimpse_abm/julia/test/`.

Did not execute the full suite, export/reporting paths, or production-scale experiments. Excluded results directories and `.docx` reports were not read. No files were modified.

