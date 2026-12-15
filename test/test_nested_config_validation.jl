module NestedConfigValidationTests
using Test
using GlimpseABM
using JSON3
const G = GlimpseABM

@testset "Unknown nested configuration fields are rejected" begin
    overrides = [
        Dict{String,Any}("AI_LEVELS" => Dict("premium" => Dict("cots" => 999.0))),
        Dict{String,Any}("SECTOR_PROFILES" => Dict("tech" => Dict("survial_threshold" => 0.0))),
        Dict{String,Any}("TRAIT_DISTRIBUTIONS" => Dict("competence" => Dict("dits" => "uniform"))),
        Dict{String,Any}("UNCERTAINTY_PERCEPTION_WEIGHTS" => Dict("actor_prior_weigth" => 0.1)),
        Dict{String,Any}("KNIGHTIAN_PRODUCER_WEIGHTS" =>
            Dict("competitive_recursion" => Dict("volatility_weigth" => 0.1))),
    ]
    for override in overrides
        cfg = EmergentConfig()
        before = G.snapshot(cfg)
        @test_throws r"Unknown.*field" G.apply_overrides!(cfg, override)
        @test G.snapshot(cfg) == before
        @test_throws r"Unknown.*field" G.copy_with_overrides(cfg, override)
    end

    # Exercise the JSON snapshot loader as well as the direct override API.
    mktempdir() do dir
        data = G.snapshot(EmergentConfig())
        data["AI_LEVELS"]["premium"]["cots"] = 999.0
        path = joinpath(dir, "invalid_config.json")
        write(path, JSON3.write(data))
        @test_throws r"Unknown.*field" G.load_config_snapshot(path)
    end

    @testset "Valid partial overrides and open dictionaries still work" begin
        cfg = EmergentConfig()
        old_quality = cfg.AI_LEVELS["premium"].info_quality
        updated = G.copy_with_overrides(cfg, Dict{String,Any}(
            "AI_LEVELS" => Dict("premium" => Dict("cost" => 999.0)),
            "TRAIT_DISTRIBUTIONS" => Dict("competence" => Dict("params" => Dict("low" => 0.2))),
        ))
        @test updated.AI_LEVELS["premium"].cost == 999.0
        @test updated.AI_LEVELS["premium"].info_quality == old_quality
        @test updated.TRAIT_DISTRIBUTIONS["competence"].params["low"] == 0.2
        @test cfg.AI_LEVELS["premium"].cost == 3500.0
        @test G._coerce_override_value(Dict{String,Float64}, Dict("custom" => 2.0)) == Dict("custom" => 2.0)
    end
end
end
