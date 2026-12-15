# Audit: numerical-rng-and-determinism
model: gpt-6 (Codex)   date: 2026-12-13T18:39:07Z

## Blocking
- none

## Should fix
- [glimpse_abm/julia/src/agents.jl:4755] The action softmax overflows at accepted positive temperatures: `exp(u/temperature)` becomes `Inf`, normalization produces `NaN`, and sampling silently falls through to `"maintain"`. Probe: include the reviewer runner with `N_AGENTS=32`; construct a BASELINE-equivalent `RobustnessCondition` whose mutator sets `DECISION_TEMPERATURE=0.001`; call `build_simulation(condition, 20260426)` and `step!(sim, 1)`. Assert finite, normalized `agent.last_outcome["action_probabilities"]`. Executed: all 32 agents had nonfinite probabilities and selected maintain. The configured production cells were not observed to trigger this boundary.
- [glimpse_abm/julia/src/agents.jl:623] Seeded selection depends on unordered-container layout. Sector sampling indexes unsorted Dict keys; the same problem reaches innovation through the Set-derived candidate vector at `glimpse_abm/julia/src/knowledge.jl:398`. Probe: compare reviewer BASELINE initialization against an otherwise identical condition applying only `sizehint!(config.SECTOR_WEIGHTS, 1024)`, using N=32 and seed 20260426. Executed: equal weight mappings produced different primary sectors for 21 agents. Separately, run BASELINE through round 5, deep-copy the simulation, resize each copied `knowledge_base.agent_knowledge` Set to 1024, and execute round 6 in both copies. Executed: identical Set contents and RNG states produced different capital for one agent. Canonicalize sampling order; these probes establish representation dependence, not a demonstrated scheduling race.

## Notes
- No production global-RNG leak was found. The bare draw at `simulation.jl:283` belongs to the unseeded fallback; all four runners supply explicit seeds. Traced stochastic helpers receive the simulation/agent RNG.
- Market, agents, and uncertainty environment share one RNG **within each simulation**. Separate simulations receive separate RNGs and mutable containers. Pairing therefore does not guarantee event-by-event random-number alignment after treatment-dependent branches diverge.
- `BASELINE`, `CANONICAL_IK`, `SEQUENTIAL_SIGNAL_BASELINE`, and `BASE_SB_C0` matched initial states across all 50 seeds at N=32. Their complete tested fingerprints matched through 12 rounds for seed 20260426. N=1000 balanced assignments matched across all 50 seeds. `POSTHOC_BASELINE` deliberately uses simultaneous decisions and is not the equivalent sequential control.
- No scheduling mismatch appeared in 64 concurrent runner calls against sequential references, or in 16 strategic-worker repetitions. Fresh processes using `-t 1` and `-t 64` produced identical baseline and cognitive-hierarchy worker fingerprints. The Python launcher explicitly starts single-threaded Julia workers.
- Unsorted action-noise allocation, innovation-type sampling, signature sampling, and domain tie-breaking remain additional ordering-sensitive sites. Julia tuple hashes used for strategic depth/uplift matched across the tested fresh processes; cross-version portability remains unverified.
- Undefined diagnostic statistics intentionally emit `NaN`/`nothing`. Full-size baseline and strategic-CH probes—N=1000, 60 rounds, seed 20260426—retained finite capital, normalized action probabilities, and checked payoff/capacity/crowding ledger fields. Neither consumed the global RNG.

## Coverage
Verified checkout `f400849`; its engine source tree equals `37b107c`.

Scanned all 17 files under `glimpse_abm/julia/src/`: `GlimpseABM.jl`, `action_keys.jl`, `agents.jl`, `config.jl`, `information.jl`, `innovation.jl`, `io.jl`, `knowledge.jl`, `market.jl`, `market_conditions.jl`, `models.jl`, `numpy_rng.jl`, `open_action.jl`, `simulation.jl`, `strategy.jl`, `uncertainty.jl`, and `utils.jl`. Applied S1–S10 scans with numerical/RNG follow-up.

Traced constructors and seed propagation; `initialize!`; `step!`; `make_decision!`; investment evaluation and maturity; `realized_return`; `capacity_crowding_terms`; `compute_roic`; information/common-error generation; knowledge acquisition, combination selection and forgetting; strategy/pivot hooks; and strategic depth, mixture, forecast, and calibration functions.

Traced `_fixed_tier_assignment.jl`, `run_reviewer_robustness_suite.jl`, `run_capacity_identification_sweep.jl`, `run_posthoc_strategic_counterfactuals.jl`, `strategic_anticipation_worker.jl`, and `run_strategic_anticipation_suite.py`: builders, seed formulas, `run_one`/`run_job`, scheduling, ownership, aggregation, and checkpoint synchronization. Inspected the four R3 ARC launch scripts, `_safe_stats.jl`, and the formal-model note’s capacity specification; incidental historical outcome language was disregarded.

Executed 107 existing checks across action-key consistency, crowding convexity, strategic anticipation, market conditions, demand clamps, and opportunity-tail controls.

Limitations: local Julia 1.12.3, not ARC 1.11.3; no exhaustive production factorial, full test suite, optional NumpyRNG runtime qualification, or checkpoint-write execution. Prohibited directories and DOCX reports were not read. No files were modified.

