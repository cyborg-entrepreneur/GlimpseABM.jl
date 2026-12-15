module VentureExportSemanticsTests
using Test, GlimpseABM, CSV, DataFrames
const G = GlimpseABM
module RR
withenv("N_AGENTS" => "4", "N_ROUNDS" => "4", "N_RUNS" => "1",
        "OUTPUT_DIR" => mktempdir()) do
    include(joinpath(@__DIR__, "..", "scripts", "run_reviewer_robustness_suite.jl"))
end
end
const BASELINE = only(filter(c -> c.name == "BASELINE", RR.all_conditions()))

@testset "Venture exports distinguish exit value and terminal traits" begin
    sim = RR.build_simulation(BASELINE, 20260426)
    sim.config.USE_NETWORK_EFFECTS = false
    sim.config.OPS_COST_INTENSITY = 0.0
    for agent in sim.agents
        agent.action_biases = Dict("maintain" => 10.0, "innovate" => -10.0,
            "explore" => -10.0, "invest" => -10.0)
    end
    failed = sim.agents[1]
    survivor = sim.agents[2]
    amounts = Dict{Int,Float64}()
    for agent in (failed, survivor)
        opp = sim.market.opportunities[agent.id]
        opp.time_to_maturity = 12
        opp.capacity = 1e12
        outcome = G.execute_action!(agent, "invest", sim.market, 0;
            opportunity=opp, estimated_return=2.0)
        @test outcome["success"]
        amounts[agent.id] = outcome["amount"]
    end
    G.set_capital!(failed, 0.0)
    failed.insolvency_rounds = sim.config.INSOLVENCY_GRACE_ROUNDS - 1
    failed.equity_streak = sim.config.INSOLVENCY_GRACE_ROUNDS - 1
    G.step!(sim, 1)
    @test !failed.alive
    @test survivor.alive
    @test failed.active_investments[1]["capital_released_at_death"]
    @test !get(survivor.active_investments[1], "capital_released_at_death", false)
    initial_innovativeness = survivor.innovativeness
    G.update_state_from_outcome!(survivor,
        Dict{String,Any}("action" => "innovate", "success" => true, "ai_used" => true);
        ai_was_accurate=true)
    @test survivor.innovativeness != initial_innovativeness
    cash_before = [G.get_capital(a) for a in sim.agents]
    ledger_before = deepcopy([a.active_investments for a in sim.agents])

    RR.write_venture_panel(BASELINE, sim, 1, 20260426)
    panel = CSV.read(joinpath(RR.OUTPUT_DIR, "venture_panel", "BASELINE_run001_venture.csv"), DataFrame)
    per_run = DataFrame(RR.summarize_simulation(BASELINE, sim, 1, 20260426))
    aggregate = RR.summarize_rows(per_run)
    dead_row = only(eachrow(panel[panel.agent_id .== failed.id, :]))
    live_row = only(eachrow(panel[panel.agent_id .== survivor.id, :]))

    @testset "Zero recovery at exit; historical principal retained separately" begin
        @test dead_row.in_flight_capital == 0.0
        @test dead_row.net_worth == G.get_capital(failed)
        @test live_row.in_flight_capital == amounts[survivor.id]
        @test live_row.net_worth ≈ G.get_capital(survivor) + amounts[survivor.id]
        for agent in (failed, survivor)
            row = only(eachrow(panel[panel.agent_id .== agent.id, :]))
            @test row.historical_book_in_flight_capital == amounts[agent.id]
            @test row.historical_book_net_worth ≈ G.get_capital(agent) + amounts[agent.id]
            @test row.written_off_in_flight_capital == (agent.alive ? 0.0 : amounts[agent.id])
            for frame in (per_run, aggregate)
                tier = only(eachrow(frame[frame.tier .== G.get_ai_level(agent), :]))
                @test tier.mean_in_flight_capital == row.in_flight_capital
                @test tier.mean_net_worth == row.net_worth
                @test tier.mean_historical_book_net_worth == row.historical_book_net_worth
                @test tier.mean_written_off_in_flight_capital == row.written_off_in_flight_capital
            end
        end
    end

    @testset "Trait columns identify their terminal measurement" begin
        for trait in (:innovativeness, :competence, :ai_trust)
            terminal = Symbol("terminal_", trait)
            @test terminal in propertynames(panel)
            @test !(trait in propertynames(panel))
            if terminal in propertynames(panel)
                @test live_row[terminal] == getproperty(survivor, trait)
            end
        end
    end
    @testset "Paired wealth reports preserve valuation and reject pooling" begin
        effects = RR.per_run_outcome_effect_panel(per_run)
        paired = RR.paired_outcome_effects(per_run)
        @test :wealth_valuation in propertynames(effects)
        @test :wealth_valuation in propertynames(paired)
        if :wealth_valuation in propertynames(paired)
            @test all(paired.wealth_valuation .== "zero_recovery_at_exit")
        end
        wealth = only(eachrow(effects[(effects.tier .== "premium") .&
            (effects.outcome .== "terminal_net_worth"), :]))
        premium = only(eachrow(per_run[per_run.tier .== "premium", :]))
        none = only(eachrow(per_run[per_run.tier .== "none", :]))
        @test wealth.effect == (premium.mean_net_worth - none.mean_net_worth) * 1.0e-3

        legacy = deepcopy(per_run)
        legacy.mean_net_worth .= legacy.mean_historical_book_net_worth
        legacy.mean_in_flight_capital .= legacy.mean_historical_book_in_flight_capital
        select!(legacy, Not([:wealth_valuation, :mean_historical_book_net_worth,
            :mean_historical_book_in_flight_capital, :mean_written_off_in_flight_capital]))
        legacy_effects = RR.paired_outcome_effects(legacy)
        @test :wealth_valuation in propertynames(legacy_effects)
        if :wealth_valuation in propertynames(legacy_effects)
            @test all(legacy_effects.wealth_valuation .== "historical_book_value")
        end
        other = deepcopy(per_run)
        other.run_idx .= 2
        other.wealth_valuation .= "historical_book_value"
        mixed = vcat(per_run, other)
        @test_throws ArgumentError RR.per_run_outcome_effect_panel(mixed)
        @test_throws ArgumentError RR.paired_outcome_effects(mixed)
        unknown = deepcopy(per_run)
        unknown.wealth_valuation .= "unknown"
        @test_throws ArgumentError RR.paired_outcome_effects(unknown)
        partial = deepcopy(per_run)
        allowmissing!(partial, :wealth_valuation)
        partial.wealth_valuation[1] = missing
        @test_throws ArgumentError RR.paired_outcome_effects(partial)
        historical_spec = [merge(RR.PAIRED_OUTCOME_SPECS[1], (
            outcome="historical_book_terminal_net_worth",
            source_column=:mean_historical_book_net_worth,
        ))]
        historical = RR.paired_outcome_effects(per_run; specs=historical_spec)
        @test all(historical.wealth_valuation .== "historical_book_value")
        historical_premium = only(eachrow(historical[historical.tier .== "premium", :]))
        @test historical_premium.mean_effect ==
            (premium.mean_historical_book_net_worth - none.mean_historical_book_net_worth) * 1.0e-3
    end
    @test [G.get_capital(a) for a in sim.agents] == cash_before
    @test [[get(inv, "capital_released_at_death", false) for inv in a.active_investments]
        for a in sim.agents] == [[get(inv, "capital_released_at_death", false) for inv in invs]
        for invs in ledger_before]
    @test [sum(inv["amount"] for inv in a.active_investments; init=0.0) for a in sim.agents] ==
        [sum(inv["amount"] for inv in invs; init=0.0) for invs in ledger_before]
end
end
