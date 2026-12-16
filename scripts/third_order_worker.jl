#!/usr/bin/env julia
"""Persistent single-threaded Julia worker for Core Suite #6:
Three-Level GPS Strategic Diffusion, Exogenous Adoption-Share & Endogenous Strategic Adoption Sweep.

Executes directly on the frozen canonical GlimpseABM engine (commit 82ac982, zero src/ edits).
Communicates via newline-delimited JSON3 over stdin/stdout for zero shared-GC contention.
"""

using GlimpseABM
using LinearAlgebra
using Random
using Statistics
using JSON3

BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "_fixed_tier_assignment.jl"))

const TIERS = ["none", "basic", "advanced", "premium"]
const N_AGENTS = 1000
const N_ROUNDS = 60

function share_tier_assignments(n_agents::Int, frontier_share::Float64, rng::AbstractRNG)::Vector{String}
    if abs(frontier_share - 0.25) < 1e-12
        return balanced_tier_assignments(n_agents, rng)
    end
    n_prem = clamp(round(Int, n_agents * frontier_share), 1, n_agents - 3)
    rem = n_agents - n_prem
    q, r = divrem(rem, 3)
    n_none = q + (r >= 1 ? 1 : 0)
    n_basic = q + (r >= 2 ? 1 : 0)
    n_adv = q
    @assert n_none + n_basic + n_adv + n_prem == n_agents
    assignments = String[]
    sizehint!(assignments, n_agents)
    append!(assignments, fill("none", n_none))
    append!(assignments, fill("basic", n_basic))
    append!(assignments, fill("advanced", n_adv))
    append!(assignments, fill("premium", n_prem))
    shuffle!(rng, assignments)
    return assignments
end

function run_job(job::Dict{String,Any})
    seed = Int(job["seed"])
    design = String(get(job, "design", "fixed_mixed"))
    is_emergent = (design == "emergent")
    f = Float64(job["frontier_share"])
    free_ai = Bool(get(job, "free_ai", false))

    cfg = EmergentConfig(
        N_AGENTS = N_AGENTS,
        N_ROUNDS = N_ROUNDS,
        RANDOM_SEED = seed,
        AGENT_AI_MODE = is_emergent ? "emergent" : "fixed",
        enable_round_logging = false,
    )
    cfg.NICHE_SIZE_LOG_SIGMA = 1.5
    cfg.OPS_COST_INTENSITY = 0.85 * Float64(job["ops_mult"])
    cfg.DERIVED_KNOWLEDGE_QUALITY_GATE = 0.55
    if free_ai
        cfg.AI_COST_INTENSITY = 0.0
    end
    if !Bool(job["follow"])
        cfg.SEQUENTIAL_DECISIONS_ENABLED = false
        cfg.SOCIAL_PROOF_WEIGHT = 0.0
    end
    if Bool(job["pivot"])
        cfg.ENABLE_PIVOT = true
    end
    if Bool(job["ts_enabled"])
        cfg.TOOL_SYMMETRY_ENABLED = true
        cfg.TOOL_SYMMETRY_DEPTH = Int(job["depth"])
        cfg.TOOL_SYMMETRY_TIERS = String[string(t) for t in job["ts_tiers"]]
        cfg.TOOL_SYMMETRY_CROSS_TIER = Bool(job["cross"])
        cfg.TOOL_SYMMETRY_PARTICIPATION = Bool(job["full"])
        cfg.TOOL_SYMMETRY_OWN_TICKET = Bool(job["full"])
        cfg.TOOL_SYMMETRY_CH = Bool(job["ch"])
        cfg.TOOL_SYMMETRY_UPLIFT_SCALE = 0.0
        cfg.TOOL_SYMMETRY_CH_FIXED_DEPTH = 0
        cfg.TOOL_SYMMETRY_CALIBRATED = false
    end
    GlimpseABM.initialize!(cfg)

    if is_emergent
        # Match run_reviewer_robustness_suite.jl ADOPT_* initialization: 100% start at "none"
        tier_dist = Dict("none" => 1.0, "basic" => 0.0, "advanced" => 0.0, "premium" => 0.0)
        sim = EmergentSimulation(config=cfg, initial_tier_distribution=tier_dist, seed=seed)
    else
        other = (1.0 - f) / 3.0
        tier_dist = Dict("none" => other, "basic" => other, "advanced" => other, "premium" => f)
        rng = MersenneTwister(seed)
        sim = EmergentSimulation(config=cfg, initial_tier_distribution=tier_dist, seed=seed)
        apply_balanced_fixed_tiers!(sim, share_tier_assignments(N_AGENTS, f, rng))
    end

    for r in 1:N_ROUNDS
        GlimpseABM.step!(sim, r)
    end

    agent_nw(a) = GlimpseABM.get_capital(a) + (
        a.alive ? sum((Float64(inv["amount"]) for inv in a.active_investments if !get(inv, "capital_released_at_death", false)); init=0.0) : 0.0
    )

    pooled_surv = mean(a.alive ? 1.0 : 0.0 for a in sim.agents)
    pooled_nw = mean(agent_nw(a) for a in sim.agents)
    n_alive_total = count(a -> a.alive, sim.agents)

    out = Dict{String,NamedTuple}()
    for t in TIERS
        ags = [a for a in sim.agents if GlimpseABM.get_ai_level(a) == t]
        n_t = length(ags)
        n_alive_t = count(a -> a.alive, ags)
        share_t = n_t / N_AGENTS
        alive_share_t = n_alive_total > 0 ? (n_alive_t / n_alive_total) : NaN
        surv = n_t > 0 ? mean(a.alive ? 1.0 : 0.0 for a in ags) : NaN
        nw = n_t > 0 ? mean(agent_nw(a) for a in ags) : NaN
        vcs_founder = Float64[]
        for a in ags
            vcs = [Float64(ev[1]) / Float64(ev[4]) for ev in a.venture_ledger if ev[4] > 0.0]
            !isempty(vcs) && push!(vcs_founder, mean(vcs))
        end
        vc = isempty(vcs_founder) ? NaN : mean(vcs_founder)
        led = [ev for a in ags for ev in a.venture_ledger if ev[4] > 0.0 && ev[1] >= 0.0]
        sat_mat = isempty(led) ? NaN : mean(Float64(ev[11]) for ev in led)
        cmult = isempty(led) ? NaN : mean(Float64(ev[15]) for ev in led)
        top5_conc = if isempty(led)
            NaN
        else
            fp_cap = Dict{Tuple{Float64,Float64},Float64}()
            tot_cap = 0.0
            for ev in led
                fp = (Base.round(Float64(ev[4]); digits=5), Base.round(Float64(ev[8]); digits=1))
                amt = Float64(ev[5])
                fp_cap[fp] = get(fp_cap, fp, 0.0) + amt
                tot_cap += amt
            end
            tot_cap > 0.0 ? sum(sort(collect(values(fp_cap)); rev=true)[1:min(5, length(fp_cap))]) / tot_cap : NaN
        end
        out[t] = (
            n=n_t,
            share=share_t,
            alive_share=alive_share_t,
            surv=surv,
            nw=nw,
            vc=vc,
            sat_mat=sat_mat,
            cmult=cmult,
            top5_conc=top5_conc,
        )
    end
    fval(x) = isfinite(x) ? x : nothing
    return Dict{String,Any}(
        "panel" => job["panel"],
        "design" => design,
        "condition" => job["condition"],
        "param_value" => f,
        "param_display" => Float64(job["param_value"]),
        "run_idx" => Int(job["run_idx"]),
        "seed" => seed,
        "n_prem" => out["premium"].n,
        "share_none" => out["none"].share,
        "share_basic" => out["basic"].share,
        "share_adv" => out["advanced"].share,
        "share_prem" => out["premium"].share,
        "alive_share_none" => fval(out["none"].alive_share),
        "alive_share_basic" => fval(out["basic"].alive_share),
        "alive_share_adv" => fval(out["advanced"].alive_share),
        "alive_share_prem" => fval(out["premium"].alive_share),
        "pooled_surv" => pooled_surv,
        "pooled_nw" => pooled_nw,
        "surv_none" => fval(out["none"].surv),
        "surv_basic" => fval(out["basic"].surv),
        "surv_adv" => fval(out["advanced"].surv),
        "surv_prem" => fval(out["premium"].surv),
        "nw_none" => fval(out["none"].nw),
        "nw_basic" => fval(out["basic"].nw),
        "nw_adv" => fval(out["advanced"].nw),
        "nw_prem" => fval(out["premium"].nw),
        "vc_none" => fval(out["none"].vc),
        "vc_adv" => fval(out["advanced"].vc),
        "vc_prem" => fval(out["premium"].vc),
        "sat_none" => fval(out["none"].sat_mat),
        "sat_prem" => fval(out["premium"].sat_mat),
        "cmult_none" => fval(out["none"].cmult),
        "cmult_prem" => fval(out["premium"].cmult),
        "top5_none" => fval(out["none"].top5_conc),
        "top5_prem" => fval(out["premium"].top5_conc),
    )
end

function main()
    println(stdout, JSON3.write(Dict("ready" => true)))
    flush(stdout)
    for line in eachline(stdin)
        s = strip(line)
        isempty(s) && continue
        job = JSON3.read(s, Dict{String,Any})
        if get(job, "cmd", "") == "shutdown"
            break
        end
        res = run_job(job)
        println(stdout, JSON3.write(res))
        flush(stdout)
    end
end

main()
