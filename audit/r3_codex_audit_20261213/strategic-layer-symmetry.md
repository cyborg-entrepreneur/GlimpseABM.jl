# Audit: strategic-layer-symmetry
model: gpt-6   date: 2026-12-13T18:39:07Z

## Blocking
- [glimpse_abm/julia/src/agents.jl:4140] `ts_private_reach` bypasses the round-start snapshot through `opportunity_signal_strength`, which reads live `opp.total_invested` at `market.jl:793`. Earlier commitments therefore change later strategic forecasts, including in NF cells. Why it blocks: Anticipation incorporates same-round rival commitments despite the snapshot. Probe: Run two native `step!` rounds with eight founders sharing an aged private opportunity; replay each ranking-stage forecast with only live invested capital restored to `TS_ROUND_START_LOAD`. This produced seven differing forecasts; the first was `0.0125372779` versus `0.0122744942`.

- [glimpse_abm/julia/src/agents.jl:4373] SB strategic ranking consumes exact same-round early-investor counts before passing scores into `tool_symmetry_multipliers`; `simulation.jl:925` supplies those counts. Why it blocks: The strategic SB cells violate the requested zero-same-round-peeking invariant, although this exposure is intentional sequential-base behavior. Probe: In an eight-founder, two-round SB `step!` fixture, replay native ranking with identical cached information and snapshots but remove `early_signals`. Fifteen opportunity forecasts changed; the first was `0.5361095953` versus `0.5318895999`.

- [glimpse_abm/julia/src/agents.jl:3576] DCAW investment utility reads live capital rather than start-of-round capital; ranking repeats this at `agents.jl:4509`. Consequently, `REAL_NF_DCAW1` does not implement its declared “start-of-round I/K” comparator. Why it blocks: The comparator incorporates earlier founders’ same-round commitments, changing the intended experimental contrast. Probe: Run native NF `step!` with DCAW=1, eight investing founders, two initially empty public opportunities, and capacity 20,000; replay utility calculations with capital restored to its round-start value. Six utilities differed; the first was `0.4687590686` versus `0.5587675505`.

## Should fix
- none

## Notes
- No exact rival private-holder census enters `ts_private_reach`. It nevertheless reads structural opportunity fields, including `truly_unknown`, through signal strength; their observability is a modeling assumption.
- All 33 cells passed configuration assertions and two-round execution checks. NF/SB, burn, free AI, DCAW, depth, tier eligibility, cross-tier reasoning, participation, own ticket, CH, uplift, and calibration switches mapped correctly apart from the timing defects above.
- A native coverage probe changed one tier’s private eligibility without changing other tiers’ `cov_t` or `vbar_t`. Calibration updates occur after all decisions; worker jobs construct fresh configurations.
- CH uses normalized Poisson weights over lower levels. Founder depth and uplift are capped at six, so nominal expected uplift can exceed effective uplift near that cap.
- All 48 existing strategic tests passed. OFF-state common simulation state matched pre-layer commit `3e9d306` bit for bit for N=20, six rounds, seed 9103, under both sequential settings, excluding timestamps and newly added configuration fields. This is bounded verification.

## Coverage
Traced `glimpse_abm/julia/src/config.jl` strategic fields/defaults and `initialize!`; `src/agents.jl` all `ts_*`/`tool_symmetry_*` functions, participation, ranking, selection, `make_decision!`, investment execution, and cost consumers; `src/simulation.jl` constructor and round phases through snapshots, forecasts, calibration, coverage, and survival counts.

Traced dependencies in `src/market.jl` signal strength, discovery, and visibility; `src/information.jl` information caching; `src/uncertainty.jl` observable-signal construction; and `src/models.jl` opportunity/information structures. Read both requested runner/worker scripts, `_fixed_tier_assignment.jl`, and the complete strategic test file. Applied scoped S1–S10 scans.

No files modified or prohibited result locations read. Full-scale experiments and the complete repository test suite were not run. The separately referenced Editor R2 specification was not located; specification checks used inline contracts and suite descriptions.