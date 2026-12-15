# Audit: dead-mechanisms-and-ablations
model: gpt-6   date: 2026-12-13T18:39:07Z

## Blocking

- [glimpse_abm/julia/src/agents.jl:3576] Capacity aversion reads live `opp.total_invested`, including earlier founders’ commitments within the same round. The sibling ranking calculation at `agents.jl:4509` repeats this leak. Consequently, `REAL_NF_DCAW1` does not implement its advertised **start-of-round** information restriction, despite disabling sequential signals and social proof. Why it blocks: the condition introduces access to contemporaneous rival commitments, confounding its claimed test of response to previously observable capacity. Probe: use `build_worker_cfg` with the `REAL_NF_DCAW1` settings, seed 811, two premium founders, networks disabled, knowledge 0.8 and investment bias +100; replace opportunities with two discovered tech opportunities having returns 25 and 2, capacity 1,000 and capital requirements 10,000. Execute `step!(sim,1)`. Observed choices were A/A with aversion zero, A/B with aversion one; reversing agent order made the other founder switch to B. Both opportunities began with zero investment.

- [glimpse_abm/julia/scripts/run_posthoc_strategic_counterfactuals.jl:138] Four targeting conditions are compared against the simultaneous `POSTHOC_BASELINE` while retaining `SEQUENTIAL_DECISIONS_ENABLED=true`: `WEAK_TARGETING_LOW`, `WEAK_TARGETING_HIGH`, `STRONG_TARGETING_PLACEBO`, and `WEAK_AGENT_TARGETING_ENDOGENOUS`. Their mutators omit the protocol override; only the baseline explicitly disables it at line 47. Why it blocks: these contrasts change the decision protocol as well as targeting, so they cannot isolate the advertised targeting mechanism. Probe: construct each condition and its selected reference through `build_simulation(...,1)`; neutralize targeting with `POSTHOC_WEAK_TARGETING_STRENGTH=0` and `POSTHOC_WEAK_AGENT_TARGETING_ENABLED=false`, then execute one `step!`. All four still diverged behaviorally from the reference; their sequential flag remained true versus false, and their outcomes contained sequential-decision metadata.

## Should fix

- [glimpse_abm/julia/src/simulation.jl:559] `NO_FORECAST_MISS_LEARNING` also removes a direct AI-trust penalty, making it broader than the advertised knowledge-revision ablation. The gated `apply_hallucination_penalty!` subtracts from domain trust at `knowledge.jl:732`; the separate trust-learning update remains active. Probe: build paired baseline/ablation simulations with seed 90210; use `execute_action!` to create a premium founder’s one-round retail investment with predicted return 2 and confidence 0.95, then force severe crowding before maturity and execute `step!`. With the same observed forecast miss, retail knowledge was 0.674858 versus 0.8, while market-analysis trust was **0.137429 versus 0.2**. Thus the toggle changes both knowledge and trust.

- [glimpse_abm/julia/src/config.jl:1888] The `venture_baseline_2024` calibration profile’s `INNOVATION_PROBABILITY=0.123` override is ineffective for production founders. `attempt_innovation!` instead reads their sector profile’s probability at `innovation.jl:189–193`; the global scalar is only a fallback. Probe: apply that calibration profile, clone the configuration, set the scalar to zero versus one, construct identically seeded simulations, and execute 24 production `step!` calls with 64 balanced-tier founders, seed 5151. Both produced 495 innovation attempts and identical compared behavioral state. This profile is not selected by the four requested production suites, limiting the immediate impact.

## Notes

- The specifically requested Round 3 switches have live paths: hard scarcity ceilings, linear heavy-tail scaling, forecast-miss learning, competition operating costs, pivoting, and S3 complement seeking. Their existence is not merely telemetry. The forecast-learning isolation problem is described above.
- The remediated `OPEN_ACTION_PIVOT` produced 71 pivots in the 64-founder, 24-round probe; baseline produced zero. Frontier S3 reached its strategy-scoring path 8,114 times and changed behavior.
- `DOSE_S1_FRONTIER_2X` and `DOSE_S1_FRONTIER_MAXX` intentionally duplicate the effective consensus treatment. The runner explicitly identifies them as saturation-verification conditions, so their clamped dose is not an undisclosed no-op.
- Dormant mechanism bookkeeping remains: `agent_domain_beliefs` is updated, but its getter `get_domain_belief` has no production caller; `invest_in_rd!` and `rd_investments` have no production behavioral consumer.
- Additional functions without callers in the scanned production paths include `get_human_information`, `get_enhanced_ai_analysis`, `get_agent_domain_knowledge`, `get_reuse_ratio`, `_perception_weight`, `compatibility_with`, `should_use_ai_for_domain`, `get_adjusted_confidence`, `compute_roe`, `add_investment!`, `get_available_capital`, `has_pending_investments`, and `portfolio_size`. Unused utility/API helpers also include `ema`, `rolling_mean`, `rolling_std`, `soft_clip`, `generate_opportunity_id`, `safe_div`, `sample_next_regime`, `aggregate_run_results`, and `run_batch`. No claimed production ablation depended on these orphan paths.
- No additional silent-zero dictionary-key defect or constructor-reset override was confirmed. The cash-only survival condition, unchanged in the ordinary short sweep, demonstrably changed survival in a controlled in-flight-capital fixture.
- Blindness limitation: the required workspace-memory lookup exposed prior audit context; a broader source search also surfaced two existing review annotations outside the excluded directories, and the strategy specification contained historical probe text. These were not used as finding evidence.

## Coverage

Applied S1–S6 and S8 across `glimpse_abm/julia/src/` and `glimpse_abm/julia/scripts/`, tracing 97 overridden configuration-field names through initialization and runtime readers.

Traced these production runners and entry points:

- `glimpse_abm/julia/scripts/run_reviewer_robustness_suite.jl`: condition mutators, `all_conditions`, `selected_conditions`, `build_config`, and `build_simulation`; all 87 expanded and 14 adoption entries, comprising 100 distinct conditions with their shared baseline.
- `glimpse_abm/julia/scripts/run_capacity_identification_sweep.jl`: all 33 cell definitions and configuration/simulation construction.
- `glimpse_abm/julia/scripts/run_posthoc_strategic_counterfactuals.jl`: all nine conditions, targeting/manipulation mutators, `reference_condition_name`, `build_config`, and `build_simulation`.
- `glimpse_abm/julia/scripts/run_strategic_anticipation_suite.py` and `strategic_anticipation_worker.jl`: all 33 `CELLS`, job dispatch, `build_worker_cfg`, and `run_job`.
- `glimpse_abm/julia/scripts/_fixed_tier_assignment.jl`: balanced assignment and application.

Scanned all 17 source files: `GlimpseABM.jl`, `action_keys.jl`, `agents.jl`, `config.jl`, `information.jl`, `innovation.jl`, `io.jl`, `knowledge.jl`, `market.jl`, `market_conditions.jl`, `models.jl`, `numpy_rng.jl`, `open_action.jl`, `simulation.jl`, `strategy.jl`, `uncertainty.jl`, and `utils.jl`.

Runtime tracing covered `initialize!`, calibration application, `EmergentSimulation`, `step!`, `make_decision!`, investment utility and portfolio ranking, `execute_action!`, investment maturation, forecast learning, survival, operating costs, AI-tier selection, `attempt_innovation!`, knowledge penalties, pivot review, strategy scoring, capacity penalties, scarcity ceilings, expected/realized returns, and strategic-anticipation readers.

Executed both requested test files: `test_action_keys.jl` and `test_robustness_suite_wiring.jl`; **127 assertions passed**. Executed single-seed, 64-founder, 24-round sweeps across the 100 robustness conditions, 33 capacity cells, and 33 strategic-worker cells; exercised all nine posthoc conditions for one round, supplemented by the focused probes above.

Verified checkout `f400849`; its `src/` tree matches `37b107c`. Full production ensembles, report exporters, statistical-output correctness, and the complete test suite were not exercised. The explicitly prohibited directories and `.docx` reports were not opened. No files were modified.

