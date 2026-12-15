module OperatingCostExitTests
using Test, GlimpseABM, CSV, DataFrames
const G = GlimpseABM
module RR
withenv("N_AGENTS" => "4", "N_ROUNDS" => "4", "N_RUNS" => "1",
        "OUTPUT_DIR" => mktempdir()) do
    include(joinpath(@__DIR__, "..", "scripts", "run_reviewer_robustness_suite.jl"))
end
end
const BASELINE = only(filter(c -> c.name == "BASELINE", RR.all_conditions()))
const ADOPTION = only(filter(c -> c.name == "ADOPT_BASELINE", RR.all_conditions()))

function fixture(condition, tier; maturity=1)
    sim = RR.build_simulation(condition, 20260426)
    sim.config.USE_NETWORK_EFFECTS = false
    sim.config.OPS_COST_INTENSITY = 1.0
    sim.config.INSOLVENCY_GRACE_ROUNDS = 100
    sim.config.SURVIVAL_COUNTS_INFLIGHT = true
    for a in sim.agents
        a.operating_cost_estimate = 0.0
        a.action_biases = Dict("maintain" => 10.0, "innovate" => -10.0,
            "explore" => -10.0, "invest" => -10.0)
        empty!(a.subscription_accounts)
    end
    agent = first(filter(a -> G.get_ai_level(a) == tier, sim.agents))
    opp = sim.market.opportunities[1]
    opp.time_to_maturity = maturity
    opp.capacity = 1e12
    opp.latent_return_potential = 10.0
    opp.latent_failure_potential = 0.0
    outcome = G.execute_action!(agent, "invest", sim.market, 0;
        opportunity=opp, estimated_return=2.0)
    @test outcome["success"]
    agent.operating_cost_estimate = 1000.0
    mc = G.get_market_conditions(sim.market)
    severity = clamp(1.0 + mc.avg_competition * 0.35 +
        max(0.0, mc.volatility - sim.config.MARKET_VOLATILITY) * 0.45, 0.7, 1.9)
    bill = G.estimate_operational_costs(agent, sim.market) * severity
    return sim, agent, opp, bill, outcome["amount"]
end

@testset "Operating bills require immediate payment" begin
    @testset "Unpaid bills exit before subscription, maturity and action" begin
        for condition in (BASELINE, ADOPTION)
            tiers = condition.design == "fixed_mixed" ? RR.AI_TIERS : ["none"]
            for tier in tiers, cash_fraction in (0.0, 0.5, prevfloat(1.0))
                sim, a, opp, bill, principal = fixture(condition, tier)
                G.set_capital!(a, bill * cash_fraction)
                a.last_action = "explore"
                a.last_subscription_charge = 37.0
                a.subscription_accounts[tier] = 1
                a.subscription_rates[tier] = 123.0
                a.subscription_deferral_remaining[tier] = 2
                traits_before = (a.innovativeness, a.competence, a.ai_trust)
                history_before = deepcopy(a.action_history)
                G.step!(sim, 1)
                @test !a.alive
                @test a.failure_round == 1
                @test a.failure_reason == "operating_cost_failure"
                @test G.get_capital(a) == 0.0
                @test a.last_action == "explore"
                @test a.action_history == history_before
                @test (a.innovativeness, a.competence, a.ai_trust) == traits_before
                @test a.last_subscription_charge == 37.0
                @test a.subscription_deferral_remaining[tier] == 2
                @test isempty(a.venture_ledger)
                @test a.total_returned == 0.0
                @test length(a.active_investments) == 1
                if !isempty(a.active_investments)
                    @test get(a.active_investments[1], "capital_released_at_death", false)
                end
                @test opp.total_invested ≈ 0.0 atol=1e-8
                @test G.opportunity_tier_investment(sim.market, opp.id, tier) ≈ 0.0 atol=1e-8
                balance = RR.terminal_balance_sheet(a)
                @test balance.net_worth == 0.0
                @test balance.historical_book_net_worth == principal
                G.step!(sim, 2)
                @test a.failure_round == 1
                @test a.failure_reason == "operating_cost_failure"
                @test isempty(a.venture_ledger)
                @test opp.total_invested ≈ 0.0 atol=1e-8
            end
        end
    end

    @testset "Exact payment and funded bills allow same-round receipts" begin
        for fraction in (1.0, nextfloat(1.0), 2.0)
            sim, a, opp, bill, principal = fixture(BASELINE, "none")
            G.set_capital!(a, bill * fraction)
            G.step!(sim, 1)
            @test a.alive
            @test isnothing(a.failure_reason)
            @test length(a.venture_ledger) == 1
            @test a.total_returned > 0.0
            @test a.last_action == "maintain"
        end
    end

    @testset "Zero bill retains existing end-of-round grace" begin
        sim, a, opp, bill, principal = fixture(BASELINE, "none"; maturity=12)
        a.operating_cost_estimate = 0.0
        G.set_capital!(a, 0.0)
        G.step!(sim, 1)
        @test a.alive
        @test isnothing(a.failure_reason)
        @test !get(a.active_investments[1], "capital_released_at_death", false)
    end

    @testset "Capacity release preserves another founder's position" begin
        sim, a, opp, bill, principal = fixture(BASELINE, "none"; maturity=12)
        other = first(filter(x -> x.id != a.id, sim.agents))
        outcome = G.execute_action!(other, "invest", sim.market, 0;
            opportunity=opp, estimated_return=2.0)
        @test outcome["success"]
        G.set_capital!(a, 0.0)
        G.step!(sim, 1)
        @test !a.alive && other.alive
        @test opp.total_invested ≈ outcome["amount"]
        @test G.opportunity_tier_investment(sim.market, opp.id, G.get_ai_level(other)) ≈ outcome["amount"]
        G.step!(sim, 2)
        @test opp.total_invested ≈ outcome["amount"]

        RR.write_venture_panel(BASELINE, sim, 1, 20260426)
        panel = CSV.read(joinpath(RR.OUTPUT_DIR, "venture_panel", "BASELINE_run001_venture.csv"), DataFrame)
        @test hasproperty(panel, :failure_reason)
        @test hasproperty(panel, :failure_round)
        if hasproperty(panel, :failure_reason) && hasproperty(panel, :failure_round)
            row = only(eachrow(panel[panel.agent_id .== a.id, :]))
            @test row.failure_reason == "operating_cost_failure"
            @test row.failure_round == 1
        end
        per_run = DataFrame(RR.summarize_simulation(BASELINE, sim, 1, 20260426))
        aggregate = RR.summarize_rows(per_run)
        for table in (per_run, aggregate)
            @test hasproperty(table, :operating_cost_failure_rate)
            if hasproperty(table, :operating_cost_failure_rate)
                row = only(eachrow(table[table.tier .== "none", :]))
                @test row.operating_cost_failure_rate == 1.0
            end
        end
    end
end
end # module
