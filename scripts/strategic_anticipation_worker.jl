#!/usr/bin/env julia
"""
Persistent single-threaded Julia worker for the Round 3 Strategic-Anticipation
production factorial. Communicates via newline-delimited JSON3 over stdin/stdout
so multi-process pools run with zero TCP sockets and zero shared-GC contention.
"""

using GlimpseABM
using LinearAlgebra
using Random
using Statistics
using JSON3

BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "_fixed_tier_assignment.jl"))

const WORKER_TIERS = ["none", "basic", "advanced", "premium"]
const WORKER_TIER_DISPLAY_LABELS = Dict(
    "none" => "none",
    "basic" => "basic_ai",
    "advanced" => "advanced_ai",
    "premium" => "frontier_ai",
)
tier_display_label(tier::AbstractString)::String =
    get(WORKER_TIER_DISPLAY_LABELS, String(tier), String(tier))

function _safe_cor(x::Vector{Float64}, y::Vector{Float64})
    length(x) < 3 && return NaN
    sx = std(x)
    sy = std(y)
    (sx == 0.0 || sy == 0.0 || !isfinite(sx) || !isfinite(sy)) && return NaN
    return cor(x, y)
end

function build_worker_cfg(job::Dict{String,Any})
    seed = Int(job["seed"])
    n_agents = Int(get(job, "n_agents", 1000))
    n_rounds = Int(get(job, "n_rounds", 60))
    cfg = EmergentConfig(
        N_AGENTS = n_agents,
        N_ROUNDS = n_rounds,
        RANDOM_SEED = seed,
        AGENT_AI_MODE = "fixed",
        enable_round_logging = false,
    )
    cfg.NICHE_SIZE_LOG_SIGMA = 1.5
    cfg.OPS_COST_INTENSITY = 0.85 * Float64(job["ops_mult"])
    cfg.DERIVED_KNOWLEDGE_QUALITY_GATE = 0.55
    if !Bool(job["follow"])
        cfg.SEQUENTIAL_DECISIONS_ENABLED = false
        cfg.SOCIAL_PROOF_WEIGHT = 0.0
    end
    if Bool(job["pivot"])
        cfg.ENABLE_PIVOT = true
    end
    if Bool(get(job, "free_ai", false))
        cfg.AI_COST_INTENSITY = 0.0
    end
    dcaw = Float64(get(job, "dcaw", 0.0))
    if dcaw > 0.0
        cfg.DECISION_CROWDING_AVERSION_WEIGHT = dcaw
    end
    depth_val = job["depth"]
    if !isnothing(depth_val)
        cfg.TOOL_SYMMETRY_ENABLED = true
        cfg.TOOL_SYMMETRY_DEPTH = Int(depth_val)
        cfg.TOOL_SYMMETRY_TIERS = String[string(t) for t in job["tiers"]]
        cfg.TOOL_SYMMETRY_CROSS_TIER = Bool(job["cross"])
        cfg.TOOL_SYMMETRY_PARTICIPATION = Bool(job["full"])
        cfg.TOOL_SYMMETRY_OWN_TICKET = Bool(job["full"])
        cfg.TOOL_SYMMETRY_CH = Bool(job["ch"])
        cfg.TOOL_SYMMETRY_UPLIFT_SCALE = Float64(job["uplift"])
        cfg.TOOL_SYMMETRY_CH_FIXED_DEPTH = Int(job["chfixed"])
        cfg.TOOL_SYMMETRY_CALIBRATED = Bool(job["calib"])
    end
    GlimpseABM.initialize!(cfg)
    return cfg
end

function run_job(job::Dict{String,Any})
    mode = String(get(job, "mode", "full"))
    cfg = build_worker_cfg(job)
    if mode == "preflight"
        return Dict{String,Any}(
            "job_id" => job["job_id"],
            "condition" => job["condition"],
            "ops_cost_intensity" => cfg.OPS_COST_INTENSITY,
            "ok" => true,
        )
    end

    seed = Int(job["seed"])
    rng = MersenneTwister(seed)
    sim = EmergentSimulation(
        config=cfg,
        initial_tier_distribution=Dict(t => 0.25 for t in WORKER_TIERS),
        seed=seed,
    )
    apply_balanced_fixed_tiers!(sim, balanced_tier_assignments(cfg.N_AGENTS, rng))
    for r in 1:cfg.N_ROUNDS
        GlimpseABM.step!(sim, r)
    end

    all_lat = Float64[]
    for a in sim.agents
        for ev in a.venture_ledger
            if ev[4] > 0.0 && ev[1] >= 0.0
                push!(all_lat, Float64(ev[4]))
            end
        end
    end
    q90_mkt = isempty(all_lat) ? Inf : quantile(all_lat, 0.90)

    tier_of = Dict(a.id => GlimpseABM.get_ai_level(a) for a in sim.agents)
    fc_nh = Dict(t => Float64[] for t in WORKER_TIERS)
    fc_re = Dict(t => Float64[] for t in WORKER_TIERS)
    for row in cfg.TS_FORECAST_LOG
        aid = Int(row[2])
        nh = row[3]
        re = row[4]
        if isfinite(nh) && isfinite(re) && haskey(tier_of, aid)
            t = tier_of[aid]
            push!(fc_nh[t], nh)
            push!(fc_re[t], re)
        end
    end
    pivots_per_agent = sum(Float64(get(st, "pivot_count", 0)) for st in sim.history; init=0.0) / length(sim.agents)

    fval(x) = isfinite(x) ? x : nothing
    rows = Dict{String,Any}[]
    for t in WORKER_TIERS
        ags = [a for a in sim.agents if GlimpseABM.get_ai_level(a) == t]
        surv = mean(a.alive ? 1.0 : 0.0 for a in ags)
        nw = mean((GlimpseABM.get_capital(a) + (a.alive ? sum((Float64(inv["amount"]) for inv in a.active_investments if !get(inv, "capital_released_at_death", false)); init=0.0) : 0.0)) for a in ags)
        inn_att = mean(Float64(a.innovation_count) for a in ags)
        inn_suc = mean(Float64(a.innovation_success_count) for a in ags)
        new_cmb = mean(Float64(a.uncertainty_metrics.new_combinations_created) for a in ags)
        niches = mean(Float64(a.uncertainty_metrics.niches_discovered) for a in ags)
        iquals = [mean(a.uncertainty_metrics.innovation_qualities) for a in ags if !isempty(a.uncertainty_metrics.innovation_qualities)]
        inn_q = isempty(iquals) ? NaN : mean(iquals)

        roics = Float64[]
        vcs_founder = Float64[]
        for a in ags
            dep = get(a.resources.performance.deployed_by_action, "invest", 0.0)
            ret = get(a.resources.performance.returned_by_action, "invest", 0.0)
            dep > 0.0 && push!(roics, ret / dep)
            vcs = [Float64(ev[1]) / Float64(ev[4]) for ev in a.venture_ledger if ev[4] > 0.0]
            !isempty(vcs) && push!(vcs_founder, mean(vcs))
        end
        invest_roic = isempty(roics) ? NaN : mean(roics)
        val_cap = isempty(vcs_founder) ? NaN : mean(vcs_founder)

        led = [ev for a in ags for ev in a.venture_ledger if ev[4] > 0.0 && ev[1] >= 0.0]
        n_mat = length(led) / length(ags)
        real_ret = isempty(led) ? NaN : mean(Float64(ev[1]) for ev in led)
        lat_mean = isempty(led) ? NaN : mean(Float64(ev[4]) for ev in led)
        top10_sight = isempty(led) ? NaN : mean(Float64(ev[4]) >= q90_mkt ? 1.0 : 0.0 for ev in led)
        sat_mat = isempty(led) ? NaN : mean(Float64(ev[11]) for ev in led)
        cmult = isempty(led) ? NaN : mean(Float64(ev[15]) for ev in led)
        rival_r = [Float64(ev[14]) / Float64(ev[8]) for ev in led if isfinite(ev[8]) && ev[8] > 0.0 && isfinite(ev[14])]
        post_rival_ratio = isempty(rival_r) ? NaN : mean(rival_r)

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

        inv_sh = mean(isempty(a.action_history) ? 0.0 : count(==("invest"), a.action_history) / length(a.action_history) for a in ags)
        inn_sh = mean(isempty(a.action_history) ? 0.0 : count(==("innovate"), a.action_history) / length(a.action_history) for a in ags)
        exp_sh = mean(isempty(a.action_history) ? 0.0 : count(==("explore"), a.action_history) / length(a.action_history) for a in ags)
        mnt_sh = mean(isempty(a.action_history) ? 0.0 : count(==("maintain"), a.action_history) / length(a.action_history) for a in ags)

        nh_v = fc_nh[t]
        re_v = fc_re[t]
        push!(rows, Dict{String,Any}(
            "condition" => job["condition"],
            "base" => job["base"],
            "family" => job["family"],
            "run_idx" => Int(job["run_idx"]),
            "seed" => seed,
            "tier" => t,
            "tier_display" => tier_display_label(t),
            "surv" => fval(surv),
            "nw" => fval(nw),
            "inn_att" => fval(inn_att),
            "inn_suc" => fval(inn_suc),
            "new_cmb" => fval(new_cmb),
            "niches" => fval(niches),
            "inn_q" => fval(inn_q),
            "invest_roic" => fval(invest_roic),
            "val_cap" => fval(val_cap),
            "n_mat" => fval(n_mat),
            "real_ret" => fval(real_ret),
            "lat_mean" => fval(lat_mean),
            "top10_sight" => fval(top10_sight),
            "sat_mat" => fval(sat_mat),
            "cmult" => fval(cmult),
            "post_rival_ratio" => fval(post_rival_ratio),
            "top5_conc" => fval(top5_conc),
            "inv_sh" => fval(inv_sh),
            "inn_sh" => fval(inn_sh),
            "exp_sh" => fval(exp_sh),
            "mnt_sh" => fval(mnt_sh),
            "pivots" => fval(pivots_per_agent),
            "fc_cor" => fval(_safe_cor(nh_v, re_v)),
            "fc_nh" => isempty(nh_v) ? nothing : fval(mean(nh_v)),
            "fc_re" => isempty(re_v) ? nothing : fval(mean(re_v)),
        ))
    end
    return Dict{String,Any}("job_id" => job["job_id"], "rows" => rows)
end

println("READY")
flush(stdout)

for line in eachline(stdin)
    s = strip(line)
    isempty(s) && continue
    s == "QUIT" && break
    job = JSON3.read(s, Dict{String,Any})
    res = run_job(job)
    println("RESULT " * JSON3.write(res))
    flush(stdout)
    GC.gc(false)
end
