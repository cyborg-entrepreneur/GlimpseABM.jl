using Test
using Random
using Statistics
using GlimpseABM

@testset "Tool-Symmetry Strategic Layer (Editor R2 Specification)" begin

    @testset "OFF-state defaults & SOCIAL_PROOF_WEIGHT" begin
        cfg = EmergentConfig(N_AGENTS=20, N_ROUNDS=4, RANDOM_SEED=101, AGENT_AI_MODE="fixed")
        @test cfg.TOOL_SYMMETRY_ENABLED == false
        @test cfg.SOCIAL_PROOF_WEIGHT == 0.25
        @test cfg.SEQUENTIAL_DECISIONS_ENABLED == true

        # Verify SOCIAL_PROOF_WEIGHT=0.0 actually removes the social-proof boost
        sim1 = EmergentSimulation(config=EmergentConfig(N_AGENTS=8, N_ROUNDS=2, RANDOM_SEED=102, AGENT_AI_MODE="fixed"), seed=102)
        cfg0 = EmergentConfig(N_AGENTS=8, N_ROUNDS=2, RANDOM_SEED=102, AGENT_AI_MODE="fixed")
        cfg0.SOCIAL_PROOF_WEIGHT = 0.0
        sim0 = EmergentSimulation(config=cfg0, seed=102)

        opp = sim1.market.opportunities[1]
        opp.competition = 0.8
        sim0.market.opportunities[1].competition = 0.8
        a1 = sim1.agents[1]
        a0 = sim0.agents[1]
        a1.traits["analytical_ability"] = 0.2
        a0.traits["analytical_ability"] = 0.2
        perc = GlimpseABM.empty_perception()
        s_with = GlimpseABM.apply_uncertainty_adjustments(a1, 2.0, opp, perc)
        s_without = GlimpseABM.apply_uncertainty_adjustments(a0, 2.0, sim0.market.opportunities[1], perc)
        @test s_with > s_without
        @test isapprox(s_with / s_without, 1.0 + 0.8 * 0.8 * 0.25; atol=1e-12)
    end

    @testset "F1: Start-of-round load snapshot prevents same-round peeking" begin
        cfg = EmergentConfig(N_AGENTS=16, N_ROUNDS=4, RANDOM_SEED=201, AGENT_AI_MODE="fixed")
        cfg.TOOL_SYMMETRY_ENABLED = true
        cfg.TOOL_SYMMETRY_DEPTH = 1
        cfg.TOOL_SYMMETRY_TIERS = ["none", "basic", "advanced", "premium"]
        cfg.TOOL_SYMMETRY_CROSS_TIER = true
        sim = EmergentSimulation(config=cfg, seed=201)
        for t in ("none", "basic", "advanced", "premium")
            cfg.TS_LAGGED_STATS["n_$t"] = 4.0
            cfg.TS_LAGGED_STATS["pi_$t"] = 0.5
            cfg.TS_LAGGED_STATS["abar_$t"] = 1_000_000.0
        end
        opp = sim.market.opportunities[1]
        opp.discovered = true
        opp.capacity = 5_000_000.0
        opp.total_invested = 2_000_000.0
        cfg.TS_ROUND_START_LOAD[opp.id] = 2_000_000.0

        ag = sim.agents[1]
        ag.fixed_ai_level = "premium"
        ag.current_ai_level = "premium"
        evals = [GlimpseABM.OpportunityEvaluation(; opportunity=opp, final_score=3.0, ai_level_used="premium", estimated_return=3.0)]
        m_before = GlimpseABM.tool_symmetry_multipliers(ag, sim.market, evals, "premium"; record_forecast=false)

        # Simulate mid-round rival commitment that should NOT be visible via TS_ROUND_START_LOAD
        opp.total_invested = 50_000_000.0
        m_after = GlimpseABM.tool_symmetry_multipliers(ag, sim.market, evals, "premium"; record_forecast=false)
        @test m_before == m_after
    end

    @testset "F2, Addendum 13 & 14: Seed-dependent depth, Poisson CH weights, capability-scaled uplift, zero RNG draw" begin
        cfg1 = EmergentConfig(N_AGENTS=20, N_ROUNDS=2, RANDOM_SEED=301, AGENT_AI_MODE="fixed")
        cfg1.TOOL_SYMMETRY_ENABLED = true
        cfg1.TOOL_SYMMETRY_DEPTH = 0  # random 1..3
        sim1 = EmergentSimulation(config=cfg1, seed=301)

        cfg2 = EmergentConfig(N_AGENTS=20, N_ROUNDS=2, RANDOM_SEED=302, AGENT_AI_MODE="fixed")
        cfg2.TOOL_SYMMETRY_ENABLED = true
        cfg2.TOOL_SYMMETRY_DEPTH = 0
        sim2 = EmergentSimulation(config=cfg2, seed=302)

        d1 = [GlimpseABM.tool_symmetry_depth(a) for a in sim1.agents]
        d2 = [GlimpseABM.tool_symmetry_depth(a) for a in sim2.agents]
        @test all(x -> x in 1:3, d1)
        @test d1 != d2  # varies across seeds

        # Zero RNG consumption
        a = sim1.agents[1]
        rng_copy = copy(a.rng)
        _ = GlimpseABM.ts_own_depth(a)
        _ = GlimpseABM.ts_ai_uplift(a)
        @test rand(a.rng) == rand(rng_copy)

        # Exact CH Poisson(1.5) weights for level 2: [p0, p1] / (p0 + p1) = [1, 1.5] / 2.5 = [0.4, 0.6]
        w2 = GlimpseABM.ts_ch_weights(2, 1.5)
        @test isapprox(w2[1], 0.4; atol=1e-12)
        @test isapprox(w2[2], 0.6; atol=1e-12)

        # Capability-scaled uplift: c_t = (0, 0.25, 0.625, 1.0)
        cfg1.TOOL_SYMMETRY_UPLIFT_SCALE = 1.0
        @test isapprox(GlimpseABM.ts_capability_index(cfg1, "none"), 0.0; atol=1e-12)
        @test isapprox(GlimpseABM.ts_capability_index(cfg1, "basic"), 0.25; atol=1e-12)
        @test isapprox(GlimpseABM.ts_capability_index(cfg1, "advanced"), 0.625; atol=1e-12)
        @test isapprox(GlimpseABM.ts_capability_index(cfg1, "premium"), 1.0; atol=1e-12)
        @test GlimpseABM.ts_expected_uplift(cfg1, "none") == 0.0
        @test isapprox(GlimpseABM.ts_expected_uplift(cfg1, "basic"), 0.5; atol=1e-12)
        @test isapprox(GlimpseABM.ts_expected_uplift(cfg1, "advanced"), 1.25; atol=1e-12)
        @test isapprox(GlimpseABM.ts_expected_uplift(cfg1, "premium"), 2.0; atol=1e-12)

        # Fixed CH depth overrides draw & uplift (Addendum 16)
        cfg1.TOOL_SYMMETRY_CH = true
        cfg1.TOOL_SYMMETRY_CH_FIXED_DEPTH = 2
        @test all(GlimpseABM.tool_symmetry_depth(ag) == 2 for ag in sim1.agents)
    end

    @testset "F3, F4, F10, Addendum 12 & 17: Cross-tier, private zero-entry, own ticket, guards, calibration" begin
        cfg = EmergentConfig(N_AGENTS=20, N_ROUNDS=4, RANDOM_SEED=401, AGENT_AI_MODE="fixed")
        cfg.TOOL_SYMMETRY_ENABLED = true
        cfg.TOOL_SYMMETRY_DEPTH = 2
        cfg.TOOL_SYMMETRY_TIERS = ["none", "basic", "advanced", "premium"]
        cfg.TOOL_SYMMETRY_CROSS_TIER = true
        sim = EmergentSimulation(config=cfg, seed=401)
        for t in ("none", "basic", "advanced", "premium")
            cfg.TS_LAGGED_STATS["n_$t"] = 250.0
            cfg.TS_LAGGED_STATS["pi_$t"] = 0.30
            cfg.TS_LAGGED_STATS["abar_$t"] = 500_000.0
        end
        opp_pub = sim.market.opportunities[1]
        opp_pub.discovered = true
        opp_pub.capacity = 10_000_000.0
        opp_pub.total_invested = 0.0
        opp_priv_own_new = sim.market.opportunities[2]
        opp_priv_own_new.discovered = false
        opp_priv_own_new.created_by = sim.agents[1].id
        opp_priv_own_new.age = 0
        opp_priv_own_new.capacity = 10_000_000.0
        opp_priv_own_new.total_invested = 0.0
        opp_priv_shared = sim.market.opportunities[3]
        opp_priv_shared.discovered = false
        opp_priv_shared.created_by = 99999
        opp_priv_shared.age = 5
        opp_priv_shared.capacity = 10_000_000.0
        opp_priv_shared.total_invested = 0.0
        cfg.TS_ROUND_START_LOAD[opp_pub.id] = 0.0
        cfg.TS_ROUND_START_LOAD[opp_priv_own_new.id] = 0.0
        cfg.TS_ROUND_START_LOAD[opp_priv_shared.id] = 0.0

        ag = sim.agents[1]
        ag.fixed_ai_level = "premium"
        ag.current_ai_level = "premium"
        evals = [
            GlimpseABM.OpportunityEvaluation(; opportunity=opp_pub, final_score=4.0, ai_level_used="premium", estimated_return=4.0),
            GlimpseABM.OpportunityEvaluation(; opportunity=opp_priv_own_new, final_score=4.0, ai_level_used="premium", estimated_return=4.0),
            GlimpseABM.OpportunityEvaluation(; opportunity=opp_priv_shared, final_score=4.0, ai_level_used="premium", estimated_return=4.0),
        ]

        # Brand-new own creation gets zero anticipated entrants -> multiplier = 1.0;
        # public AND aged non-exclusive privately-discovered opportunities get > 0 anticipated entrants.
        m_base = GlimpseABM.tool_symmetry_multipliers(ag, sim.market, evals, "premium"; record_forecast=true)
        @test m_base[1] < 1.0
        @test m_base[2] == 1.0
        @test cfg.TS_LAST_NHAT[ag.id][opp_priv_own_new.id] == 0.0
        @test cfg.TS_LAST_NHAT[ag.id][opp_pub.id] > 0.0
        @test cfg.TS_LAST_NHAT[ag.id][opp_priv_shared.id] > 0.0

        # At depth = 1, shared-private opportunity has strictly fewer (or equal) anticipated entrants than an identical public one
        cfg.TOOL_SYMMETRY_DEPTH = 1
        _ = GlimpseABM.tool_symmetry_multipliers(ag, sim.market, evals, "premium"; record_forecast=true)
        @test cfg.TS_LAST_NHAT[ag.id][opp_priv_shared.id] <= cfg.TS_LAST_NHAT[ag.id][opp_pub.id]
        cfg.TOOL_SYMMETRY_DEPTH = 2
        _ = GlimpseABM.tool_symmetry_multipliers(ag, sim.market, evals, "premium"; record_forecast=true)

        # Observable private reach increases monotonically with tier search capacity
        r_none = GlimpseABM.ts_private_reach(cfg, "none", opp_priv_shared, ag.id)
        r_basic = GlimpseABM.ts_private_reach(cfg, "basic", opp_priv_shared, ag.id)
        r_adv = GlimpseABM.ts_private_reach(cfg, "advanced", opp_priv_shared, ag.id)
        r_prem = GlimpseABM.ts_private_reach(cfg, "premium", opp_priv_shared, ag.id)
        @test 0.0 < r_none < r_basic < r_adv < r_prem <= 1.0

        # F3: Changing pi_none changes multiplier when CROSS_TIER=true
        cfg.TS_LAGGED_STATS["pi_none"] = 0.0
        m_no_none = GlimpseABM.tool_symmetry_multipliers(ag, sim.market, evals, "premium"; record_forecast=false)
        @test m_no_none[1] > m_base[1]
        cfg.TS_LAGGED_STATS["pi_none"] = 0.30

        # Addendum 12: own ticket adds load and strictly lowers multiplier when above threshold
        cfg.TOOL_SYMMETRY_OWN_TICKET = true
        m_own = GlimpseABM.tool_symmetry_multipliers(ag, sim.market, evals, "premium"; record_forecast=false)
        @test m_own[1] < m_base[1]
        cfg.TOOL_SYMMETRY_OWN_TICKET = false

        # Addendum 17: calibrated factor scales forecast
        cfg.TOOL_SYMMETRY_CALIBRATED = true
        cfg.TS_CALIB_SUMS["R|premium|premium"] = 10.0
        cfg.TS_CALIB_SUMS["F|premium|premium"] = 99.0
        @test isapprox(GlimpseABM.ts_calib_factor(cfg, "premium", "premium"), 11.0 / 100.0; atol=1e-12)
        m_cal = GlimpseABM.tool_symmetry_multipliers(ag, sim.market, evals, "premium"; record_forecast=false)
        @test m_cal[1] > m_base[1]
        cfg.TOOL_SYMMETRY_CALIBRATED = false

        # F10: numerical guards (NaN score, tiny temperature overflow, invalid capacity)
        evals_nan = [GlimpseABM.OpportunityEvaluation(; opportunity=opp_pub, final_score=NaN, ai_level_used="premium", estimated_return=2.0)]
        @test GlimpseABM.tool_symmetry_multipliers(ag, sim.market, evals_nan, "premium"; record_forecast=false) == [1.0]

        old_T = cfg.DECISION_TEMPERATURE
        cfg.DECISION_TEMPERATURE = 1e-300
        m_tinyT = GlimpseABM.tool_symmetry_multipliers(ag, sim.market, evals, "premium"; record_forecast=false)
        @test all(isfinite, m_tinyT)
        cfg.DECISION_TEMPERATURE = old_T
    end

    @testset "End-to-end production step! integration (F5, F6, Addendum 12/13/14/17)" begin
        cfg = EmergentConfig(N_AGENTS=40, N_ROUNDS=6, RANDOM_SEED=501, AGENT_AI_MODE="fixed")
        cfg.SEQUENTIAL_DECISIONS_ENABLED = false
        cfg.SOCIAL_PROOF_WEIGHT = 0.0
        cfg.ENABLE_PIVOT = true
        cfg.TOOL_SYMMETRY_ENABLED = true
        cfg.TOOL_SYMMETRY_TIERS = ["none", "basic", "advanced", "premium"]
        cfg.TOOL_SYMMETRY_CROSS_TIER = true
        cfg.TOOL_SYMMETRY_PARTICIPATION = true
        cfg.TOOL_SYMMETRY_OWN_TICKET = true
        cfg.TOOL_SYMMETRY_CH = true
        cfg.TOOL_SYMMETRY_UPLIFT_SCALE = 1.0
        cfg.TOOL_SYMMETRY_CALIBRATED = true
        sim = EmergentSimulation(config=cfg, seed=501)
        tiers = ["none", "basic", "advanced", "premium"]
        for (i, a) in enumerate(sim.agents)
            t = tiers[mod1(i, 4)]
            a.fixed_ai_level = t
            a.current_ai_level = t
        end
        for r in 1:6
            GlimpseABM.step!(sim, r)
        end
        # F5: n_t matches living counts after survival check; lagged cov_t & vbar_t populated
        for t in tiers
            living = count(a -> a.alive && GlimpseABM.get_ai_level(a) == t, sim.agents)
            @test cfg.TS_LAGGED_STATS["n_$t"] == Float64(living)
            if living > 0
                @test 0.0 < cfg.TS_LAGGED_STATS["cov_$t"] <= 1.0
                @test cfg.TS_LAGGED_STATS["vbar_$t"] >= 1.0
            end
        end
        # F6: forecast log populated from round >= 2 with finite entries
        @test !isempty(cfg.TS_FORECAST_LOG)
        @test all(row -> row[1] >= 2.0 && isfinite(row[3]) && row[4] >= 0.0, cfg.TS_FORECAST_LOG)
        # Addendum 17: calibration sums populated
        @test !isempty(cfg.TS_CALIB_SUMS)
    end

    @testset "Codex Audit Regressions: Full NF Simultaneous Snapshot Isolation (P1, P2, B1-B4, SF-1)" begin
        # P1: DCAW utility AND ranking must be invariant to same-round opp.total_invested mutations
        cfg = EmergentConfig(N_AGENTS=8, N_ROUNDS=2, RANDOM_SEED=601, AGENT_AI_MODE="fixed")
        cfg.SEQUENTIAL_DECISIONS_ENABLED = false
        cfg.DECISION_CROWDING_AVERSION_WEIGHT = 1.0
        sim = EmergentSimulation(config=cfg, seed=601)
        oppA = Opportunity(id="dcaw_A", discovered=true, sector="tech",
                           latent_return_potential=5.0, capacity=1_000_000.0,
                           total_invested=0.0, config=cfg)
        oppB = Opportunity(id="dcaw_B", discovered=true, sector="tech",
                           latent_return_potential=3.0, capacity=1_000_000.0,
                           total_invested=0.0, config=cfg)
        cfg.TS_ROUND_START_LOAD["dcaw_A"] = 0.0
        cfg.TS_ROUND_START_LOAD["dcaw_B"] = 0.0
        cfg.TS_ROUND_START_SIGNAL["dcaw_A"] = GlimpseABM.opportunity_signal_strength(oppA)
        cfg.TS_ROUND_START_SIGNAL["dcaw_B"] = GlimpseABM.opportunity_signal_strength(oppB)
        ag = sim.agents[1]
        ag.fixed_ai_level = "premium"; ag.current_ai_level = "premium"
        mc = GlimpseABM.get_market_conditions(sim.market)
        perc = GlimpseABM.empty_perception()
        rng_u = copy(ag.rng)
        u_before = GlimpseABM.calculate_investment_utility(ag, [oppA, oppB], mc, perc; ai_level="premium")
        ag.rng = copy(rng_u)
        ev_before = GlimpseABM.evaluate_portfolio_opportunities(ag, [oppA, oppB], mc, perc; ai_level="premium", market=sim.market)
        # Mid-round rival commits heavily into oppA
        oppA.total_invested = 20_000_000.0
        ag.rng = copy(rng_u)
        u_after = GlimpseABM.calculate_investment_utility(ag, [oppA, oppB], mc, perc; ai_level="premium")
        ag.rng = copy(rng_u)
        ev_after = GlimpseABM.evaluate_portfolio_opportunities(ag, [oppA, oppB], mc, perc; ai_level="premium", market=sim.market)
        @test u_before == u_after
        @test first(ev_before).opportunity.id == "dcaw_A"
        @test first(ev_after).opportunity.id == "dcaw_A"
        @test first(ev_before).final_score == first(ev_after).final_score

        # P2 & B1: ts_private_reach AND opportunity_discovery_probability use round-start snapshots
        cfg2 = EmergentConfig(N_AGENTS=8, N_ROUNDS=2, RANDOM_SEED=602, AGENT_AI_MODE="fixed")
        cfg2.SEQUENTIAL_DECISIONS_ENABLED = false
        cfg2.TOOL_SYMMETRY_ENABLED = true
        sim2 = EmergentSimulation(config=cfg2, seed=602)
        oppP = Opportunity(id="priv_P", discovered=false, created_by=999, age=4,
                           sector="tech", latent_return_potential=3.0,
                           capacity=1_000_000.0, total_invested=0.0, config=cfg2)
        cfg2.TS_ROUND_START_LOAD["priv_P"] = 0.0
        cfg2.TS_ROUND_START_SIGNAL["priv_P"] = GlimpseABM.opportunity_signal_strength(oppP)
        ag2 = sim2.agents[1]
        ag2.resources.knowledge["tech"] = 0.8
        r_before = GlimpseABM.ts_private_reach(cfg2, "premium", oppP, ag2.id)
        pdisc_before = GlimpseABM.opportunity_discovery_probability(sim2.market, ag2, oppP, "premium")
        oppP.total_invested = 25_000_000.0
        oppP.competition = 5.0
        oppP.market_impact = 5.0
        r_after = GlimpseABM.ts_private_reach(cfg2, "premium", oppP, ag2.id)
        pdisc_after = GlimpseABM.opportunity_discovery_probability(sim2.market, ag2, oppP, "premium")
        @test r_before == r_after
        @test pdisc_before == pdisc_after

        # B2: NF pivot review reads TS_ROUND_START_LOAD, not live opp.total_invested
        cfg_p = EmergentConfig(N_AGENTS=4, N_ROUNDS=2, RANDOM_SEED=603, ENABLE_PIVOT=true,
                               PIVOT_DETERIORATION_GAIN=2.0, SEQUENTIAL_DECISIONS_ENABLED=false)
        sim_p = EmergentSimulation(config=cfg_p, seed=603)
        ag_p = sim_p.agents[1]
        opp_piv = Opportunity(id="piv_nf", latent_return_potential=2.5, latent_failure_potential=0.15,
                              complexity=0.4, sector="tech", capacity=1_000_000.0,
                              total_invested=100_000.0, config=cfg_p)
        cfg_p.TS_ROUND_START_LOAD["piv_nf"] = 100_000.0
        push!(ag_p.active_investments, Dict{String,Any}(
            "opportunity_id" => opp_piv.id, "opportunity" => opp_piv,
            "amount" => 50_000.0, "round_invested" => 1, "maturity_round" => 13,
            "ai_level" => "premium", "ai_label" => "premium",
            "estimated_return" => 1.3, "instrument_estimated_return" => 1.3,
            "capacity_saturation_at_entry" => 0.1, "perceived_crowding_at_commitment" => 0.0,
            "decision_confidence" => 0.4, "sector" => "tech",
        ))
        opp_piv.total_invested = 20_000_000.0  # rival commits same round
        n_piv, _, _, _ = GlimpseABM.review_and_pivot_investments!(ag_p, 7, GlimpseABM.empty_perception())
        @test n_piv == 0

        # B3: Perception signal reads TS_ROUND_START_LOAD, invariant to same-round investments
        mc_p = GlimpseABM.get_market_conditions(sim_p.market)
        opp_sig = Opportunity(id="sig_nf", discovered=true, sector="tech",
                              latent_return_potential=3.0, capacity=1_000_000.0,
                              total_invested=0.0, config=cfg_p)
        cfg_p.TS_ROUND_START_LOAD["sig_nf"] = 0.0
        p1 = GlimpseABM.perceive_uncertainty(sim_p.uncertainty_env, ag_p.traits, [opp_sig], mc_p;
                                             ai_level="premium", agent_id=ag_p.id, sector_knowledge=ag_p.resources.knowledge)
        opp_sig.total_invested = 20_000_000.0
        p2 = GlimpseABM.perceive_uncertainty(sim_p.uncertainty_env, ag_p.traits, [opp_sig], mc_p;
                                             ai_level="premium", agent_id=ag_p.id, sector_knowledge=ag_p.resources.knowledge)
        @test p1.actor_ignorance.level == p2.actor_ignorance.level

        # B4: Same-round pivot disconfirmation does not leak into peer perception on same round
        sim_p.market.current_round = 7
        mc_r7 = GlimpseABM.get_market_conditions(sim_p.market)
        peer = sim_p.agents[2]
        rec_before = GlimpseABM.perceive_uncertainty(sim_p.uncertainty_env, peer.traits, [opp_sig], mc_r7;
                                                     ai_level="premium", agent_id=peer.id, sector_knowledge=peer.resources.knowledge)
        # Force a rival pivot on round 7
        cfg_p.TS_ROUND_START_LOAD["piv_nf"] = 20_000_000.0
        n_piv2, _, _, _ = GlimpseABM.review_and_pivot_investments!(
            ag_p, 7, GlimpseABM.empty_perception(); uncertainty_env=sim_p.uncertainty_env
        )
        @test n_piv2 == 1
        rec_after = GlimpseABM.perceive_uncertainty(sim_p.uncertainty_env, peer.traits, [opp_sig], mc_r7;
                                                    ai_level="premium", agent_id=peer.id, sector_knowledge=peer.resources.knowledge)
        @test rec_before.competitive_recursion.level == rec_after.competitive_recursion.level

        # SF-1: Subnormal positive DECISION_TEMPERATURE (nextfloat(0.0)) selects argmax, not maintain fallback
        cfg_sub = EmergentConfig(N_AGENTS=4, N_ROUNDS=2, DECISION_TEMPERATURE=nextfloat(0.0), RANDOM_SEED=604)
        sim_sub = EmergentSimulation(config=cfg_sub, seed=604)
        mc_sub = GlimpseABM.get_market_conditions(sim_sub.market)
        out_sub = GlimpseABM.make_decision!(sim_sub.agents[1], sim_sub.market.opportunities, mc_sub, sim_sub.market, 1;
                                            uncertainty_env=sim_sub.uncertainty_env,
                                            info_system=sim_sub.info_system,
                                            innovation_engine=sim_sub.innovation_engine)
        @test get(out_sub, "action", "") != "maintain"

        # Residual B2: Culled opportunity with active investments is snapshotted at round start in NF step!
        # Check BOTH forward and reversed agent order AND frozen signal snapshot.
        for rev_order in (false, true)
            cfg_cull = EmergentConfig(N_AGENTS=2, N_ROUNDS=10, RANDOM_SEED=605, ENABLE_PIVOT=true,
                                      PIVOT_DETERIORATION_GAIN=2.0, SEQUENTIAL_DECISIONS_ENABLED=false,
                                      SOCIAL_PROOF_WEIGHT=0.0)
            sim_cull = EmergentSimulation(config=cfg_cull, seed=605)
            culled_opp = Opportunity(id="culled_shared", discovered=true, sector="tech",
                                     latent_return_potential=2.5, latent_failure_potential=0.15,
                                     complexity=0.4, capacity=1_000_000.0, total_invested=3_000_000.0,
                                     config=cfg_cull)
            expected_sig = GlimpseABM.opportunity_signal_strength(culled_opp)
            # Do NOT push culled_opp into sim_cull.market.opportunities (simulates post-cull state)
            for ag_c in sim_cull.agents
                push!(ag_c.active_investments, Dict{String,Any}(
                    "opportunity_id" => culled_opp.id, "opportunity" => culled_opp,
                    "amount" => 1_500_000.0, "round_invested" => 1, "maturity_round" => 20,
                    "ai_level" => "premium", "ai_label" => "premium",
                    "estimated_return" => 1.3, "instrument_estimated_return" => 1.3,
                    "capacity_saturation_at_entry" => 0.5, "perceived_crowding_at_commitment" => 0.0,
                    "decision_confidence" => 0.4, "sector" => "tech",
                ))
            end
            rev_order && reverse!(sim_cull.agents)
            GlimpseABM.step!(sim_cull, 7)
            @test cfg_cull.TS_ROUND_START_LOAD["culled_shared"] == 3_000_000.0
            @test cfg_cull.TS_ROUND_START_SIGNAL["culled_shared"] == expected_sig
            @test all(a -> isempty(filter(inv -> get(inv, "opportunity_id", "") == "culled_shared", a.active_investments)), sim_cull.agents)
        end

        # NF Innovation reuse isolation: same-round rival combination is excluded from sample_signature
        # even when re-recorded onto a previously expired lookback signature.
        tr_nf = GlimpseABM.CombinationTracker()
        GlimpseABM.record_combination!(tr_nf, "a||b", "inn_r1"; round=1)
        @test GlimpseABM.sample_signature(tr_nf; max_round=9, lookback=2, rng=MersenneTwister(1)) === nothing
        GlimpseABM.record_combination!(tr_nf, "a||b", "inn_r10_rival"; round=10)
        @test GlimpseABM.sample_signature(tr_nf; max_round=9, lookback=2, rng=MersenneTwister(1)) === nothing
        @test GlimpseABM.sample_signature(tr_nf; max_round=10, lookback=2, rng=MersenneTwister(1)) == "a||b"
        GlimpseABM.record_combination!(tr_nf, "c||d", "inn_r10_new"; round=10)
        @test GlimpseABM.is_new_signature(tr_nf, "c||d"; max_round=9) == true
        @test GlimpseABM.is_new_signature(tr_nf, "c||d"; max_round=10) == false
    end
end
