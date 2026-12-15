module OutcomeActionAttributionTests

using Test
using Random
using GlimpseABM

module ReviewerSuite
withenv("N_AGENTS" => "1000", "N_ROUNDS" => "60", "N_RUNS" => "1") do
    include(joinpath(@__DIR__, "..", "scripts", "run_reviewer_robustness_suite.jl"))
end
end

const G = GlimpseABM
const RR = ReviewerSuite
const SEED = 20260426
const BASELINE = only(filter(c -> c.name == "BASELINE", RR.all_conditions()))
const ADOPTION = only(filter(c -> c.name == "ADOPT_BASELINE", RR.all_conditions()))

function attribution_simulation(condition; action="maintain")
    config = RR.build_config(condition, SEED)
    config.N_AGENTS = 4
    config.OPS_COST_INTENSITY = 0.0
    config.USE_NETWORK_EFFECTS = false
    distribution = condition.design == "emergent" ? Dict("none" => 1.0) :
        Dict(tier => 0.25 for tier in RR.AI_TIERS)
    sim = EmergentSimulation(config=config, initial_tier_distribution=distribution, seed=SEED)
    if condition.design != "emergent"
        RR.apply_balanced_fixed_tiers!(sim, RR.balanced_tier_assignments(4, MersenneTwister(SEED)))
    end
    for agent in sim.agents
        agent.action_biases = Dict(a => (a == action ? 10.0 : -10.0)
            for a in ("maintain", "innovate", "explore", "invest"))
    end
    return sim
end

@testset "Outcome action attribution" begin
    @testset "Canonical mixed tiers remain fixed" begin
        sim = attribution_simulation(BASELINE)
        @test BASELINE.design == "fixed_mixed"
        @test sim.config.AGENT_AI_MODE == "fixed"
        @test sort([a.fixed_ai_level for a in sim.agents]) == sort(RR.AI_TIERS)
    end

    @testset "Matured investments preserve innovativeness" begin
        # Exercise step!'s no-AI, AI-with-estimate, and AI-without-estimate
        # branches. The forced maintenance action isolates maturity learning.
        for condition in (BASELINE, ADOPTION)
            tiers = condition.design == "emergent" ? ["none"] : RR.AI_TIERS
            for tier in tiers, latent in (0.5, 10.0),
                previous in ("innovate", "maintain", "invest", "explore"),
                has_estimate in (false, true)
                @testset "$(condition.name) $tier latent=$latent previous=$previous estimate=$has_estimate" begin
                    sim = attribution_simulation(condition)
                    agent = first(filter(a -> G.get_ai_level(a) == tier, sim.agents))
                    opp = sim.market.opportunities[1]
                    opp.time_to_maturity = 1
                    opp.capacity = 1e12
                    opp.latent_return_potential = latent
                    opp.latent_failure_potential = 0.0
                    outcome = G.execute_action!(agent, "invest", sim.market, 0;
                        opportunity=opp, estimated_return=2.0)
                    @test outcome["success"]
                    if !has_estimate
                        # Reproduce a legacy pending record with no stored forecast.
                        # Omitting execute_action!'s kwarg still stores a neutral estimate.
                        delete!(agent.active_investments[end], "estimated_return")
                        delete!(agent.active_investments[end], "instrument_estimated_return")
                    end
                    @test !isnothing(G._stored_instrument_estimate(agent.active_investments[end])) == has_estimate
                    agent.last_action = previous
                    agent.innovativeness = 0.5
                    agent.traits["innovativeness"] = 0.5

                    G.step!(sim, 1)

                    @test length(agent.venture_ledger) == 1
                    @test isempty(agent.active_investments)
                    @test agent.last_action == "maintain"
                    @test agent.innovation_count == 0
                    realized_return = agent.venture_ledger[1][1]
                    successful = realized_return >=
                        1.0 + max(0.0, sim.config.INVESTMENT_SUCCESS_ROI_THRESHOLD)
                    @test successful == (latent == 10.0)
                    @test agent.innovativeness == 0.5
                    @test agent.traits["innovativeness"] == 0.5
                end
            end
        end
    end

    @testset "Immediate innovation still learns through step!" begin
        sim = attribution_simulation(BASELINE; action="innovate")
        for agent in sim.agents
            agent.innovativeness = 0.5
            agent.traits["innovativeness"] = 0.5
        end
        G.step!(sim, 1)
        for agent in sim.agents
            @test agent.last_action == "innovate"
            @test agent.innovation_count == 1
            @test agent.last_outcome["action"] == "innovate"
            expected = agent.last_outcome["success"] ? 0.51 : 0.495
            @test agent.innovativeness ≈ expected
            @test agent.traits["innovativeness"] == agent.innovativeness
        end
    end

    @testset "Outcome identity governs learning independently of last_action" begin
        agent = attribution_simulation(BASELINE).agents[1]
        for success in (false, true), action in ("innovate", "explore", "invest", nothing)
            agent.innovativeness = 0.5
            agent.traits["innovativeness"] = 0.5
            agent.last_action = action == "innovate" ? "maintain" : "innovate"
            outcome = Dict{String,Any}("success" => success, "ai_used" => false)
            if !isnothing(action)
                outcome["action"] = action
            end
            competence_before = agent.competence
            momentum = agent.trait_momentum * get(agent.traits, "cognitive_style", 0.8)
            expected_competence = momentum * competence_before + (1.0 - momentum) * success

            G.update_state_from_outcome!(agent, outcome)

            expected_innovativeness = action == "innovate" ? (success ? 0.51 : 0.495) : 0.5
            @test agent.innovativeness ≈ expected_innovativeness
            @test agent.traits["innovativeness"] == agent.innovativeness
            @test agent.competence ≈ expected_competence
        end
    end
end

end # module
