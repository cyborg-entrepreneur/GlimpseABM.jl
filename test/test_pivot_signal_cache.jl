module PivotSignalCacheTests
using Test
using GlimpseABM
const G = GlimpseABM

@testset "Observable evidence refreshes saturated caches" begin
    @testset "Replacement at constant record count" begin
        env = KnightianUncertaintyEnvironment(EmergentConfig())
        for i in 1:env._ai_signal_history
            G.record_observable_ai_disconfirmation!(env, 7, i, "premium", "market_analysis";
                suspected_ai_failure=false, accuracy_score=1.0)
        end
        before = G._rolling_ai_signal_stats_cached(env, 8)
        @test before.disconfirmation_rate == 0.0
        for i in 1:2
            G.record_observable_ai_disconfirmation!(env, 8, i, "premium", "market_analysis";
                suspected_ai_failure=true, ai_confidence=0.95, accuracy_score=0.0)
            @test length(G._observable_ai_disconfirmation_records(env)) == env._ai_signal_history
            fresh = G._rolling_ai_signal_stats(env)
            cached = G._rolling_ai_signal_stats_cached(env, 8)
            @test fresh.disconfirmation_rate ≈ i / 100
            @test cached == fresh
            @test G._rolling_ai_signal_stats_cached(env, 8) === cached
        end
    end

    @testset "Native pivot updates same-round uncertainty" begin
        config = EmergentConfig(N_AGENTS=4, N_ROUNDS=8, ENABLE_PIVOT=true,
            OPS_COST_INTENSITY=0.0)
        sim = EmergentSimulation(config=config, seed=20260426)
        for agent in sim.agents
            agent.action_biases = Dict("maintain" => 10.0, "innovate" => -10.0,
                "explore" => -10.0, "invest" => -10.0)
        end
        agent = sim.agents[1]
        agent.fixed_ai_level = "premium"
        agent.current_ai_level = "premium"
        opp = sim.market.opportunities[1]
        opp.time_to_maturity = 12
        outcome = G.execute_action!(agent, "invest", sim.market, 0;
            opportunity=opp, estimated_return=0.01)
        @test outcome["success"]
        agent.active_investments[1]["ai_confidence"] = 0.95
        env = sim.uncertainty_env
        for i in 1:env._ai_signal_history
            G.record_observable_ai_disconfirmation!(env, 7, i, "premium", "market_analysis";
                suspected_ai_failure=false, accuracy_score=1.0)
        end

        G.step!(sim, 8)

        @test sim.history[end]["pivot_count"] == 1
        @test length(G._observable_ai_disconfirmation_records(env)) == env._ai_signal_history
        fresh = G._rolling_ai_signal_stats(env)
        cached = G._rolling_ai_signal_stats_cached(env, 8)
        @test fresh.disconfirmation_rate ≈ 0.01
        @test fresh.excess_miscalibration > 0.0
        @test cached == fresh
        @test env.actor_ignorance_state["hallucination_rate"] == fresh.disconfirmation_rate
    end
end
end
