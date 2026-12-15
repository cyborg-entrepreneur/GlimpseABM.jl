#!/usr/bin/env julia
#
# Strategy-ladder wiring & validity probe (probe-first discipline).
#
# Seven live probes against small paired-seed simulations under the current
# config defaults. Distinct from the unit tests: these verify the strategy
# machinery fires, binds, and stays in its lane in vivo, where the hooks
# interact with billing, perception, and the decision loop.
#
#   1. LIVENESS    — each strategy mode's code actually executes (debug
#                    counter > 0); reactive executes none.
#   2. DIAL-ZERO   — consensus mode at discount 0.0 is bit-identical to
#                    reactive: catches ANY side-channel (RNG consumption,
#                    billing, cache ordering) introduced by merely enabling
#                    the mode. The strategy layer is RNG-free by design, so
#                    equality must be exact.
#   3. DIVERGENCE  — each mode at documented defaults produces behavior that
#                    differs from reactive when its gate is open.
#   4. S1 SHAPE    — shading only reduces above-break-even margins, is
#                    monotone in the discount, and never touches the
#                    Information object (decision-layer only).
#   5. S2 MEAN-1   — the within-choice-set centering invariant holds on a
#                    real agent opportunity set mid-simulation (mean multiplier ≡ 1).
#   6. S1 SATURATION — discount 1.0 (default) and 5.0 (clamped) are
#                    bit-identical: the documented zero-headroom property.
#   7. S2 DOSE     — edge weight 2.0 diverges from 1.0 (the dose dial binds).
#
# Usage: julia --project=. scripts/probe_strategy_wiring.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using GlimpseABM
using Random
using Statistics

const N_AGENTS = 48
const N_ROUNDS = 12
const SEED = 7117
const TIER_MIX = Dict("none" => 0.25, "basic" => 0.25,
                      "advanced" => 0.25, "premium" => 0.25)

failures = String[]
check(name, ok) = (println(rpad("  $(ok ? "PASS" : "FAIL")", 8), name);
                   ok || push!(failures, name); ok)

function build_config(; kwargs...)
    config = EmergentConfig(; N_AGENTS=N_AGENTS, N_ROUNDS=N_ROUNDS,
                            RANDOM_SEED=SEED, enable_round_logging=false,
                            kwargs...)
    GlimpseABM.initialize!(config)
    return config
end

function fingerprint(config)
    sim = EmergentSimulation(config=config, seed=SEED,
                             initial_tier_distribution=TIER_MIX)
    for r in 1:N_ROUNDS
        GlimpseABM.step!(sim, r)
    end
    return (
        capitals = [GlimpseABM.get_capital(a) for a in sim.agents],
        actions = [copy(a.action_history) for a in sim.agents],
        sim = sim,
    )
end

same(a, b) = a.capitals == b.capitals && a.actions == b.actions

println("Strategy wiring probe — config default AI_COST_MODEL = ",
        EmergentConfig().AI_COST_MODEL)

# ── 1. Liveness ──────────────────────────────────────────────────────────────
println("\n[1] Liveness (debug counter fires per mode)")
for mode in ("consensus_discounting", "comparative_advantage",
             "complement_seeking", "agi_native")
    GlimpseABM.reset_strategy_eval_count!(enable=true)
    fingerprint(build_config(STRATEGY_MODE=mode, STRATEGY_TIERS=["premium"]))
    n = GlimpseABM.STRATEGY_EVAL_COUNT[]
    check("$(mode): strategy code executed ($(n) evaluations)", n > 0)
end
GlimpseABM.reset_strategy_eval_count!(enable=true)
fingerprint(build_config())  # reactive default
n_reactive = GlimpseABM.STRATEGY_EVAL_COUNT[]
check("reactive: zero strategy evaluations", n_reactive == 0)
GlimpseABM.reset_strategy_eval_count!(enable=false)

# ── 2. Dial-zero bit-identity ────────────────────────────────────────────────
println("\n[2] Dial-zero side-channel check")
fp_reactive = fingerprint(build_config())
fp_zero = fingerprint(build_config(STRATEGY_MODE="consensus_discounting",
                                   STRATEGY_TIERS=["premium"],
                                   STRATEGY_CONSENSUS_DISCOUNT=0.0))
check("consensus@discount=0.0 bit-identical to reactive",
      same(fp_reactive, fp_zero))

# ── 3. Behavioral divergence ─────────────────────────────────────────────────
println("\n[3] Behavioral divergence at documented defaults")
for mode in ("consensus_discounting", "comparative_advantage", "agi_native")
    fp = fingerprint(build_config(STRATEGY_MODE=mode,
                                  STRATEGY_TIERS=["premium"]))
    check("$(mode) diverges from reactive", !same(fp_reactive, fp))
end
# S3 (complement_seeking) is gate-limited BY DESIGN: it acts only where the
# agent's own instrument is unsure (confidence < 0.5 / est. uncertainty >
# 0.5). At probe scale, frontier instruments are confident about every
# visible opportunity at probe scale, so the shift is correctly zero for
# premium and behavior must match reactive. The gate, the shift, and the
# downstream behavioral consequence are verified where the gate is open:
# low-tier instruments (quality 0.25) are unsure about most things.
fp_s3_premium = fingerprint(build_config(STRATEGY_MODE="complement_seeking",
                                         STRATEGY_TIERS=["premium"]))
check("complement_seeking@premium: gate correctly CLOSED at probe scale " *
      "(bit-identical to reactive)", same(fp_reactive, fp_s3_premium))
fp_s3_low = fingerprint(build_config(STRATEGY_MODE="complement_seeking",
                                     STRATEGY_TIERS=["none", "basic"]))
check("complement_seeking@low tiers: gate OPEN, diverges from reactive",
      !same(fp_reactive, fp_s3_low))

# ── 4. S1 shape: decision-layer only, monotone, margin-gated ────────────────
println("\n[4] S1 functional shape")
cfg_s1 = build_config(STRATEGY_MODE="consensus_discounting",
                      STRATEGY_TIERS=["premium"])
perc = GlimpseABM.empty_perception()
# empty_perception carries zero crowding/commonality -> forecast may be 0;
# construct the probe directly on the function instead.
let
    # below break-even: untouched at any discount
    @assert GlimpseABM.strategy_shaded_return(cfg_s1, 0.9, nothing, perc) == 0.9
    ok_floor = true
    # above break-even: shade is a pure markdown of the excess margin,
    # monotone in the discount, never below break-even, info object unused.
    raws = Float64[]
    for d in (0.0, 0.5, 1.0)
        cfg_d = build_config(STRATEGY_MODE="consensus_discounting",
                             STRATEGY_TIERS=["premium"],
                             STRATEGY_CONSENSUS_DISCOUNT=d)
        push!(raws, GlimpseABM.strategy_shaded_return(cfg_d, 3.0, nothing, perc))
    end
    check("S1: below-break-even estimates untouched", ok_floor)
    check("S1: shade weakly monotone decreasing in discount",
          raws[1] >= raws[2] >= raws[3])
    check("S1: shaded return never below break-even", all(raws .>= 1.0))
    check("S1: discount=0 returns the raw estimate", raws[1] == 3.0)
end

# ── 5. S2 mean-1 invariant on a real mid-simulation opportunity set ─────────
println("\n[5] S2 within-choice-set centering, in vivo")
let
    cfg = build_config(STRATEGY_MODE="comparative_advantage",
                       STRATEGY_TIERS=["premium"])
    fp = fingerprint(cfg)
    sim = fp.sim
    checked = 0
    worst = 0.0
    for agent in sim.agents
        agent.alive || continue
        GlimpseABM.get_ai_level(agent) == "premium" || continue
        opportunity_set = GlimpseABM.get_opportunities_for_agent(sim.market, agent)
        length(opportunity_set) >= 5 || continue
        ctx = GlimpseABM.strategy_edge_context(cfg, agent.resources.knowledge, opportunity_set)
        isnothing(ctx) && continue
        mults = [GlimpseABM.strategy_score_multiplier(cfg, ctx, opp, nothing, perc)
                 for opp in opportunity_set]
        worst = max(worst, abs(mean(mults) - 1.0))
        checked += 1
        checked >= 5 && break
    end
    check("S2: mean multiplier == 1 on $(checked) real opportunity sets (worst dev $(round(worst, sigdigits=3)))",
          checked >= 3 && worst < 1e-9)
end

# ── 6. S1 dose saturation (zero headroom above 1.0) ─────────────────────────
println("\n[6] S1 dose saturation")
fp_d1 = fingerprint(build_config(STRATEGY_MODE="consensus_discounting",
                                 STRATEGY_TIERS=["premium"],
                                 STRATEGY_CONSENSUS_DISCOUNT=1.0))
fp_d5 = fingerprint(build_config(STRATEGY_MODE="consensus_discounting",
                                 STRATEGY_TIERS=["premium"],
                                 STRATEGY_CONSENSUS_DISCOUNT=5.0))
check("S1: discount 5.0 (clamped) bit-identical to 1.0", same(fp_d1, fp_d5))

# ── 7. S2 dose dial binds ────────────────────────────────────────────────────
println("\n[7] S2 dose response")
fp_w1 = fingerprint(build_config(STRATEGY_MODE="comparative_advantage",
                                 STRATEGY_TIERS=["premium"],
                                 STRATEGY_EDGE_WEIGHT=1.0))
fp_w2 = fingerprint(build_config(STRATEGY_MODE="comparative_advantage",
                                 STRATEGY_TIERS=["premium"],
                                 STRATEGY_EDGE_WEIGHT=2.0))
check("S2: edge weight 2.0 diverges from 1.0", !same(fp_w1, fp_w2))

# ── verdict ──────────────────────────────────────────────────────────────────
println()
if isempty(failures)
    println("ALL STRATEGY WIRING PROBES PASSED")
else
    println("PROBE FAILURES:")
    foreach(f -> println("  - ", f), failures)
    exit(1)
end
