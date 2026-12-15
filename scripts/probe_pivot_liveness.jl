#!/usr/bin/env julia
# ============================================================================
# probe_pivot_liveness.jl — A1 pivot-trigger calibration probe
#
# Run before OPEN_ACTION_* cells to confirm that the pivot trigger is active at
# the selected gain.
#
# This probe runs BASELINE and a high-crowding-style cell at gain values
# {1.0, 2.0, 3.0}, reporting pivot counts/rates plus the observed
# deterioration distribution. OPEN_ACTION_* conditions can then choose a gain
# where the pivot option is materially exercised while preserving the default
# configuration.
#
# Login-safe: small N, short horizon, single process, no threads.
#   julia --project=. scripts/probe_pivot_liveness.jl
# ============================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using GlimpseABM
using Logging
using Printf
using Statistics

const N_AGENTS = 64
const N_ROUNDS = 40
const SEEDS = (11, 23, 47)
const GAINS = (1.0, 2.0, 3.0)

"HIGH-crowding-style market: mirrors the suite's market_dense_low_capacity!."
function high_crowding!(config::EmergentConfig)
    config.OPPORTUNITY_BASE_CAPACITY *= 0.60
    config.CROWDING_CAPACITY_RATIO_K = 1.10
    config.CROWDING_STRENGTH_LAMBDA = 2.25
    return nothing
end

const CELLS = (
    ("BASELINE", c -> nothing),
    ("HIGH_CROWDING", high_crowding!),
)

function run_cell(cell_mut!; gain::Float64)
    pivots = 0
    invests = 0
    recovered = 0.0
    committed = 0.0
    GlimpseABM.reset_pivot_deterioration_samples!()
    for seed in SEEDS
        config = EmergentConfig(N_AGENTS=N_AGENTS, N_ROUNDS=N_ROUNDS,
                                RANDOM_SEED=seed, ENABLE_PIVOT=true,
                                PIVOT_DETERIORATION_GAIN=gain,
                                enable_round_logging=false)
        cell_mut!(config)
        GlimpseABM.initialize!(config)
        sim = EmergentSimulation(config=config, seed=seed)
        for r in 1:N_ROUNDS
            stats = GlimpseABM.step!(sim, r)
            pivots += Int(stats["pivot_count"])
            invests += Int(stats["invest_count"])
            recovered += Float64(stats["pivot_capital_recovered"])
            committed += Float64(stats["pivot_capital_committed"])
        end
    end
    det = copy(GlimpseABM.PIVOT_DETERIORATION_SAMPLES)
    return (pivots=pivots, invests=invests, recovered=recovered,
            committed=committed, deterioration=det)
end

function qstr(v::Vector{Float64})
    isempty(v) && return "(no trigger evaluations)"
    qs = quantile(v, [0.50, 0.90, 0.99])
    @sprintf("p50=%.3f p90=%.3f p99=%.3f max=%.3f (n=%d, share>0: %.1f%%)",
             qs[1], qs[2], qs[3], maximum(v), length(v),
             100 * count(>(0.0), v) / length(v))
end

function main()
    println("=" ^ 76)
    println("A1 PIVOT TRIGGER CALIBRATION PROBE")
    println("Reports pivot activity for OPEN_ACTION_* gain choices.")
    println("N_AGENTS=$(N_AGENTS), N_ROUNDS=$(N_ROUNDS), seeds=$(SEEDS)")
    println("=" ^ 76)

    # Deterioration sampling uses the open-action diagnostics flag.
    GlimpseABM.set_open_action_count_enabled!(true)

    results = Dict{Tuple{String,Float64},Any}()
    for (cell_name, cell_mut!) in CELLS, gain in GAINS
        results[(cell_name, gain)] = run_cell(cell_mut!; gain=gain)
    end

    GlimpseABM.set_open_action_count_enabled!(false)
    GlimpseABM.reset_pivot_deterioration_samples!()

    println()
    @printf("%-15s %6s %8s %8s %9s %10s\n",
            "cell", "gain", "pivots", "invests", "pivot/inv", "recov_rate")
    println("-" ^ 62)
    for (cell_name, _) in CELLS, gain in GAINS
        r = results[(cell_name, gain)]
        rate = r.invests > 0 ? 100 * r.pivots / r.invests : NaN
        rec = r.committed > 0 ? r.recovered / r.committed : NaN
        @printf("%-15s %6.1f %8d %8d %8.2f%% %10.3f\n",
                cell_name, gain, r.pivots, r.invests, rate, rec)
    end

    println()
    println("Observed deterioration distribution (per trigger evaluation):")
    for (cell_name, _) in CELLS, gain in GAINS
        r = results[(cell_name, gain)]
        println("  $(rpad(cell_name, 15)) gain=$(gain): ", qstr(r.deterioration))
    end

    println()
    println("Interpretation: pick the smallest gain with a materially live arm")
    println("(target ≈1–3% of invests at BASELINE, single-digit % at HIGH")
    println("crowding) and set it in the OPEN_ACTION_* suite conditions — the")
    println("config DEFAULT stays 1.0 (bit-identical).")
    return results
end

with_logger(SimpleLogger(stderr, Logging.Warn)) do
    main()
end
