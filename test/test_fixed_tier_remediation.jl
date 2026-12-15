using Test
using Random
using Statistics

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using GlimpseABM

@testset "Fixed-tier remediation regression suite (Issues #1-#6)" begin

    @testset "Issue #1: Smooth scarcity ceiling is strictly monotonic and nests hard cap / linear" begin
        cfg = EmergentConfig()
        opp_low = Opportunity(id="o_low", latent_return_potential=4.0, latent_failure_potential=0.12,
                              complexity=0.4, sector="tech", component_scarcity=0.5, config=cfg)
        opp_mid = Opportunity(id="o_mid", latent_return_potential=7.0, latent_failure_potential=0.12,
                              complexity=0.4, sector="tech", component_scarcity=0.5, config=cfg)
        opp_hi  = Opportunity(id="o_hi",  latent_return_potential=15.0, latent_failure_potential=0.12,
                              complexity=0.4, sector="tech", component_scarcity=0.5, config=cfg)

        e_low = GlimpseABM.expected_uncrowded_return(opp_low, cfg)
        e_mid = GlimpseABM.expected_uncrowded_return(opp_mid, cfg)
        e_hi  = GlimpseABM.expected_uncrowded_return(opp_hi, cfg)
        @test e_low < e_mid < e_hi
        # Realized-return-multiple scale (not raw 15x latent scale)
        @test 1.0 < e_low < 3.0
        @test 2.0 < e_hi < 6.0

        # Legacy hard cap (scale=0.0) flattens opp_mid and opp_hi identically
        cfg_hard = EmergentConfig(SCARCITY_DIMINISHING_SCALE=0.0)
        @test isapprox(
            GlimpseABM.expected_uncrowded_return(opp_mid, cfg_hard),
            GlimpseABM.expected_uncrowded_return(opp_hi, cfg_hard);
            atol=1e-12,
        )

        # Linear heavy-tail exceeds smooth diminishing returns above the knee
        cfg_lin = EmergentConfig(HEAVY_TAIL_RETURNS=true)
        @test GlimpseABM.expected_uncrowded_return(opp_hi, cfg_lin) > e_hi
    end

    @testset "Issue #2 & #3: Calibrated forecasts, proportional noise, and AI-only error ablations" begin
        cfg = EmergentConfig()
        opp = Opportunity(id="o_cal", latent_return_potential=6.0, latent_failure_potential=0.15,
                          complexity=0.4, sector="tech", component_scarcity=0.5, config=cfg)
        target = GlimpseABM.expected_uncrowded_return(opp, cfg)

        # "none" has zero AI hallucinations; AI error/bias ablations leave "none" bit-identical
        @test cfg.AI_DOMAIN_CAPABILITIES["none"]["market_analysis"].hallucination_rate == 0.0
        sys_base = GlimpseABM.InformationSystem(cfg)
        cfg_noerr = EmergentConfig(HALLUCINATION_INTENSITY=0.0, OVERCONFIDENCE_INTENSITY=0.0, AI_BIAS_INTENSITY=0.0)
        sys_noerr = GlimpseABM.InformationSystem(cfg_noerr)
        info_none_base = GlimpseABM.get_information(sys_base, opp, "none"; agent_id=1, rng=MersenneTwister(42))
        info_none_noerr = GlimpseABM.get_information(sys_noerr, opp, "none"; agent_id=1, rng=MersenneTwister(42))
        @test info_none_base.estimated_return == info_none_noerr.estimated_return
        @test info_none_base.confidence == info_none_noerr.confidence
        @test info_none_base.contains_hallucination === false

        # Proportional noise creates a monotone estimation-error gradient none > basic > advanced > premium
        errs = Dict{String,Float64}()
        for tier in ("none", "basic", "advanced", "premium")
            sys = GlimpseABM.InformationSystem(EmergentConfig(HALLUCINATION_INTENSITY=0.0))
            rng = MersenneTwister(123)
            e = Float64[]
            for i in 1:400
                GlimpseABM.clear_cache!(sys)
                inf = GlimpseABM.get_information(sys, opp, tier; agent_id=i, rng=rng)
                push!(e, abs(inf.estimated_return - target))
            end
            errs[tier] = mean(e)
        end
        @test errs["none"] > errs["basic"] > errs["advanced"] > errs["premium"]
        @test errs["premium"] < 0.25
    end

    @testset "Issue #4b & #4c: Parameterized opcost surcharge and bounded base-sector path_complexity" begin
        cfg_zero = EmergentConfig(N_AGENTS=4, N_ROUNDS=2, RANDOM_SEED=7, COMPETITION_OPCOST_WEIGHT=0.0)
        cfg_high = EmergentConfig(N_AGENTS=4, N_ROUNDS=2, RANDOM_SEED=7, COMPETITION_OPCOST_WEIGHT=0.5, COMPETITION_OPCOST_MAX_MULT=1.4)
        sim_z = EmergentSimulation(config=cfg_zero, seed=7)
        sim_h = EmergentSimulation(config=cfg_high, seed=7)
        ag_z = sim_z.agents[1]; ag_h = sim_h.agents[1]
        ag_h.operating_cost_estimate = ag_z.operating_cost_estimate
        crowded_opp = Opportunity(id="c1", latent_return_potential=3.0, latent_failure_potential=0.1,
                                  complexity=0.5, sector="tech", competition=5.0, config=cfg_high)
        push!(ag_z.active_investments, Dict{String,Any}("opportunity" => crowded_opp))
        push!(ag_h.active_investments, Dict{String,Any}("opportunity" => crowded_opp))
        c_z = GlimpseABM.estimate_operational_costs(ag_z, sim_z.market)
        c_h = GlimpseABM.estimate_operational_costs(ag_h, sim_h.market)
        @test isapprox(c_z, ag_z.operating_cost_estimate * cfg_zero.OPS_COST_INTENSITY; atol=1e-9)
        @test isapprox(c_h, c_z * 1.4; atol=1e-9)  # capped at COMPETITION_OPCOST_MAX_MULT

        # path_complexity stays in [0, 1] even with 12 distinct niche sub-sector strings
        env = sim_z.uncertainty_env
        niche_opps = [
            Opportunity(id="n_$i", latent_return_potential=2.5, latent_failure_potential=0.15,
                        complexity=0.4, sector="$(sec)_$(mod)", config=cfg_zero)
            for (i, (sec, mod)) in enumerate([
                ("tech", "digital"), ("tech", "specialized"), ("tech", "local"),
                ("retail", "budget"), ("retail", "local"), ("retail", "sustainable"),
                ("service", "digital"), ("service", "specialized"), ("service", "local"),
                ("manufacturing", "sustainable"), ("manufacturing", "budget"), ("manufacturing", "local"),
            ])
        ]
        mc = GlimpseABM.get_market_conditions(sim_z.market)
        perc = GlimpseABM.perceive_uncertainty(
            env, ag_z.traits, niche_opps, mc;
            ai_level="premium",
            sector_knowledge=Dict("tech" => 0.05),
            agent_id=ag_z.id,
        )
        # Compare 12 niche sub-sectors vs 4 base sectors: after collapsing to base
        # sectors and clamping to [0, 1], perceived indeterminism matches the 4 base sectors.
        base_opps = [
            Opportunity(id="b_$i", latent_return_potential=2.5, latent_failure_potential=0.15,
                        complexity=0.4, sector=sec, config=cfg_zero)
            for (i, sec) in enumerate(["tech", "retail", "service", "manufacturing"])
        ]
        perc_base = GlimpseABM.perceive_uncertainty(
            env, ag_z.traits, base_opps, mc;
            ai_level="premium",
            sector_knowledge=Dict("tech" => 0.05),
            agent_id=ag_z.id,
        )
        @test isapprox(perc.practical_indeterminism.indeterminism_level,
                       perc_base.practical_indeterminism.indeterminism_level; atol=0.005)
    end

    @testset "Issue #5: Opportunity scaling, endowed components, S3 relative trigger, focal I/K pivot" begin
        # BASE_OPPORTUNITIES scales proportionally at N=1000
        @test GlimpseABM.get_scaled_opportunities(EmergentConfig(BASE_OPPORTUNITIES=5), 1000) == 40
        @test GlimpseABM.get_scaled_opportunities(EmergentConfig(BASE_OPPORTUNITIES=10), 1000) == 80
        @test GlimpseABM.get_scaled_opportunities(EmergentConfig(BASE_OPPORTUNITIES=3), 1000) == 24

        # ENABLE_OPPORTUNITY_COMPONENTS populates endowed opps and matches component IDs in perception
        cfg_comp = EmergentConfig(N_AGENTS=8, N_ROUNDS=2, RANDOM_SEED=19, ENABLE_OPPORTUNITY_COMPONENTS=true, OPPORTUNITY_N_COMPONENTS=3)
        sim_comp = EmergentSimulation(config=cfg_comp, seed=19)
        @test all(opp -> length(opp.knowledge_components) == 3, sim_comp.market.opportunities)
        ag = sim_comp.agents[1]
        comp_ids = Set(sim_comp.market.opportunities[1].knowledge_components)
        mc = GlimpseABM.get_market_conditions(sim_comp.market)
        perc_match = GlimpseABM.perceive_uncertainty(
            sim_comp.uncertainty_env, ag.traits, [sim_comp.market.opportunities[1]], mc;
            ai_level="premium", agent_knowledge=comp_ids, sector_knowledge=ag.resources.knowledge, agent_id=ag.id,
        )
        @test perc_match.actor_ignorance.level < 0.99  # component match succeeds without error

        # S3 relative choice-set trigger activates for frontier high-confidence pool (>= 4 opps with spread)
        cfg_s3 = EmergentConfig(STRATEGY_MODE="complement_seeking", STRATEGY_TIERS=["premium"])
        sys_s3 = GlimpseABM.InformationSystem(cfg_s3)
        opps_s3 = [
            Opportunity(id="s3_$i", latent_return_potential=3.0, latent_failure_potential=0.10 + 0.04 * i,
                        complexity=0.3 + 0.1 * i, sector="tech", config=cfg_s3)
            for i in 1:6
        ]
        for (i, o) in enumerate(opps_s3)
            sys_s3.information_cache[(o.id, "premium", 1)] = Information(
                estimated_return=1.8, estimated_uncertainty=0.10 + 0.04 * i,
                confidence=0.95 - 0.01 * i,
            )
        end
        perc_s3 = GlimpseABM.empty_perception()
        shift_s3 = GlimpseABM.strategy_complement_action_shift(cfg_s3, opps_s3, sys_s3, "premium", 1, perc_s3)
        @test shift_s3 > 0.0

        # Focal opportunity I/K triggers pivot even when market-wide perceived crowding is flat (0.0 -> 0.0)
        cfg_piv = EmergentConfig(N_AGENTS=4, N_ROUNDS=2, RANDOM_SEED=31, ENABLE_PIVOT=true, PIVOT_DETERIORATION_GAIN=2.0)
        sim_piv = EmergentSimulation(config=cfg_piv, seed=31)
        ag_piv = sim_piv.agents[1]
        opp_piv = Opportunity(id="piv_ik", latent_return_potential=2.5, latent_failure_potential=0.15,
                              complexity=0.4, sector="tech", capacity=1_000_000.0, total_invested=4_500_000.0, config=cfg_piv)
        push!(ag_piv.active_investments, Dict{String,Any}(
            "opportunity_id" => opp_piv.id,
            "opportunity" => opp_piv,
            "amount" => 50_000.0,
            "round_invested" => 1,
            "maturity_round" => 13,
            "ai_level" => "premium",
            "ai_label" => "premium",
            "estimated_return" => 1.3,
            "instrument_estimated_return" => 1.3,
            "capacity_saturation_at_entry" => 0.5,
            "perceived_crowding_at_commitment" => 0.0,
            "decision_confidence" => 0.4,
            "sector" => "tech",
        ))
        perc_flat = GlimpseABM.empty_perception()  # market crowding = 0.0 -> 0.0 (unchanged!)
        n_piv, _, _, _ = GlimpseABM.review_and_pivot_investments!(ag_piv, 7, perc_flat)
        @test n_piv == 1
    end

    @testset "Issue #6: Minor engine bugs (explore return multiple, scarcity order, bet-sizing floor)" begin
        # Non-cash explore outcome returns nothing (never 0.0x wipeout)
        exp_out = Dict{String,Any}("action" => "explore", "amount" => 5_000.0, "success" => true)
        @test GlimpseABM._experience_return_multiple(exp_out) === nothing

        # Brand-new knowledge combination has scarcity 1.0 before record_usage!
        cfg_inn = EmergentConfig(N_AGENTS=4, N_ROUNDS=2, RANDOM_SEED=51)
        sim_inn = EmergentSimulation(config=cfg_inn, seed=51)
        kb = sim_inn.knowledge_base
        fresh_ids = [kb.knowledge_registry[1].id, kb.knowledge_registry[2].id]
        @test GlimpseABM.get_combination_scarcity(kb, fresh_ids) == 1.0
        GlimpseABM.record_usage!(kb, fresh_ids)
        @test GlimpseABM.get_combination_scarcity(kb, fresh_ids) < 1.0

        # Equalized-information placebo (NO_INFORMATION_ADVANTAGE_FREE):
        # has_ai_info_advantage is false when tier info_quality == none info_quality,
        # preventing asymmetric AI domain_trust decay solely from tier labels.
        cfg_pl = EmergentConfig(N_AGENTS=4, N_ROUNDS=2, RANDOM_SEED=52)
        @test has_ai_info_advantage(cfg_pl, "none") == false
        @test has_ai_info_advantage(cfg_pl, "basic") == true
        @test has_ai_info_advantage(cfg_pl, "premium") == true
        none_cfg = cfg_pl.AI_LEVELS["none"]
        cfg_pl.AI_LEVELS["premium"] = GlimpseABM.AILevelConfig(
            0.0, "none", none_cfg.info_quality, none_cfg.info_breadth, 0.0)
        @test has_ai_info_advantage(cfg_pl, "premium") == false
    end

    @testset "Codex Audit Regressions: Placebo zero (P3), Softmax (P5), S3 ties (P6), Reuse sig (P7)" begin
        # P3: NO_INFORMATION_ADVANTAGE_FREE exact zero label-swap & homogeneous invariance
        function _make_no_info_adv_cfg()
            c = EmergentConfig(N_AGENTS=16, N_ROUNDS=20, AI_COST_INTENSITY=0.0)
            nc = c.AI_LEVELS["none"]
            for t in ("basic", "advanced", "premium")
                c.AI_LEVELS[t] = GlimpseABM.AILevelConfig(0.0, "none", nc.info_quality, nc.info_breadth, 0.0)
                c.AI_DOMAIN_CAPABILITIES[t] = deepcopy(c.AI_DOMAIN_CAPABILITIES["none"])
                c.AI_QUALITY_BOOST[t] = c.AI_QUALITY_BOOST["none"]
                c.AI_INFORMATION_QUALITY_BOOSTS[t] = c.AI_INFORMATION_QUALITY_BOOSTS["none"]
                c.AI_EXECUTION_SUCCESS_MULTIPLIERS[t] = c.AI_EXECUTION_SUCCESS_MULTIPLIERS["none"]
                c.AI_TOKEN_DEPTH_MULTIPLIER[t] = c.AI_TOKEN_DEPTH_MULTIPLIER["none"]
            end
            return c
        end
        s1 = EmergentSimulation(config=_make_no_info_adv_cfg(), seed=7101)
        s2 = EmergentSimulation(config=_make_no_info_adv_cfg(), seed=7101)
        for i in 1:16
            s1.agents[i].fixed_ai_level = i <= 8 ? "none" : "premium"
            s2.agents[i].fixed_ai_level = i <= 8 ? "premium" : "none"
            s1.agents[i].current_ai_level = s1.agents[i].fixed_ai_level
            s2.agents[i].current_ai_level = s2.agents[i].fixed_ai_level
        end
        for r in 1:20
            step!(s1, r); step!(s2, r)
        end
        @test maximum(abs(get_capital(s1.agents[i]) - get_capital(s2.agents[i])) for i in 1:16) == 0.0
        @test all(i -> s1.agents[i].alive == s2.agents[i].alive, 1:16)
        @test all(i -> s1.agents[i].action_history == s2.agents[i].action_history, 1:16)

        # P5: Extreme low DECISION_TEMPERATURE does not overflow softmax into maintain fallback
        cfg_t = EmergentConfig(N_AGENTS=4, N_ROUNDS=2, DECISION_TEMPERATURE=0.001, RANDOM_SEED=7102)
        sim_t = EmergentSimulation(config=cfg_t, seed=7102)
        ag_t = sim_t.agents[1]
        mc_t = GlimpseABM.get_market_conditions(sim_t.market)
        out_t = GlimpseABM.make_decision!(ag_t, sim_t.market.opportunities, mc_t, sim_t.market, 1;
                                          uncertainty_env=sim_t.uncertainty_env,
                                          info_system=sim_t.info_system,
                                          innovation_engine=sim_t.innovation_engine)
        @test get(out_t, "action", "") != "maintain"

        # P6: S3 relative complement targeting does not fire on all-tied high confidence
        cfg_s3t = EmergentConfig(N_AGENTS=4, N_ROUNDS=2, STRATEGY_MODE="complement_seeking",
                                 STRATEGY_TIERS=["premium"], STRATEGY_COMPLEMENT_SHIFT=0.25)
        sys_s3t = InformationSystem(cfg_s3t)
        opps_s3t = [Opportunity(id="tie_$k", latent_return_potential=2.0, latent_failure_potential=0.1,
                                complexity=0.3, sector="tech", config=cfg_s3t) for k in 1:4]
        for (k, o) in enumerate(opps_s3t)
            sys_s3t.information_cache[(o.id, "premium", 1)] = GlimpseABM.Information(;
                estimated_return=2.0, estimated_uncertainty=0.1 + 0.05 * k,
                confidence=0.95, actual_accuracy=0.95, contains_hallucination=false,
                domain="market_analysis",
            )
        end
        # High conf tied at 0.95 while uncertainty varies (0.15, 0.20, 0.25, 0.30):
        # tied conf must NOT trigger c <= conf_q25 on all 4 opps, so only the 2 opps
        # with u > median qualify -> availability = 0.5 (half the 4/4 full shift).
        perc_s3t = GlimpseABM.empty_perception()
        shift_tied_conf = GlimpseABM.strategy_complement_action_shift(cfg_s3t, opps_s3t, sys_s3t, "premium", 1, perc_s3t)
        full_shift = GlimpseABM.complement_shift(
            GlimpseABM.market_signal_commonality(perc_s3t), 1.0, Float64(cfg_s3t.STRATEGY_COMPLEMENT_SHIFT)
        )
        @test 0.0 < shift_tied_conf < full_shift
        # And if BOTH conf AND unc are tied at high-conf / low-unc, shift MUST be 0.0
        for o in opps_s3t
            sys_s3t.information_cache[(o.id, "premium", 1)] = GlimpseABM.Information(;
                estimated_return=2.0, estimated_uncertainty=0.15,
                confidence=0.95, actual_accuracy=0.95, contains_hallucination=false,
                domain="market_analysis",
            )
        end
        @test GlimpseABM.strategy_complement_action_shift(cfg_s3t, opps_s3t, sys_s3t, "premium", 1, perc_s3t) == 0.0

        # P7: Innovation combination_signature component count always matches knowledge_components
        cfg_r = EmergentConfig(N_AGENTS=4, N_ROUNDS=2, INNOVATION_PROBABILITY=1.0,
                               INNOVATION_REUSE_PROBABILITY=0.75, RANDOM_SEED=7103)
        GlimpseABM.initialize!(cfg_r)
        kb_r = GlimpseABM.KnowledgeBase(cfg_r)
        kb_r.agent_knowledge[1] = Set([k.id for k in kb_r.knowledge_registry])
        tracker_r = GlimpseABM.CombinationTracker()
        sig5 = join(sort([k.id for k in kb_r.knowledge_registry[1:5]]), "||")
        GlimpseABM.record_combination!(tracker_r, sig5, "seed_inn")
        eng_r = GlimpseABM.InnovationEngine(cfg_r, kb_r, tracker_r)
        ag_r = EmergentAgent(1, cfg_r; initial_capital=1_000_000.0, primary_sector="tech",
                             fixed_ai_level="premium", rng=MersenneTwister(11))
        for k in keys(ag_r.traits); ag_r.traits[k] = 1.0; end
        ag_r.competence = 1.0; ag_r.innovativeness = 1.0
        mc_r = GlimpseABM.get_market_conditions(MarketEnvironment(cfg_r; rng=MersenneTwister(11)))
        inn_r = GlimpseABM.attempt_innovation!(eng_r, ag_r, mc_r, 1; ai_level="premium", rng=MersenneTwister(11))
        @test !isnothing(inn_r)
        @test length(split(inn_r.combination_signature, "||")) == length(inn_r.knowledge_components)
        @test inn_r.combination_signature == sig5
        @test length(inn_r.knowledge_components) == 5
    end
end
