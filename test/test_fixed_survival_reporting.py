"""Regression checks for the production exhibit builders and ATE statistical helpers."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_etp_results_v11_arc as builder
import build_etp_results_r3_arc as r3_builder
import estimate_outcome_ates as ate_mod


class FixedSurvivalReportingTests(unittest.TestCase):
    def test_emergent_condition_does_not_enter_family_or_adjustment(self):
        effects = pd.DataFrame([
            dict(condition="FIXED_A", design="fixed_mixed", tier="premium", mean_te_pp=-2.0, sd_te_pp=3.0, n_runs=50),
            dict(condition="FIXED_B", design="fixed_mixed", tier="premium", mean_te_pp=0.1, sd_te_pp=3.0, n_runs=50),
            dict(condition="ADOPT_BASELINE", design="emergent", tier="premium", mean_te_pp=-30.0, sd_te_pp=1.0, n_runs=50),
        ])
        actual = builder.add_holm_to_survival_battery(effects)
        self.assertEqual(set(actual.condition), {"FIXED_A", "FIXED_B"})
        self.assertTrue((actual.holm_family_n == 2).all())
        expected = builder.holm_adjust(builder.t_pvalue(effects.mean_te_pp[:2], effects.sd_te_pp[:2], effects.n_runs[:2]))
        self.assertEqual(actual.p_holm_fixed.tolist(), expected.tolist())

    def test_design_metadata_is_required_and_validated(self):
        effects = pd.DataFrame([dict(condition="A", tier="premium", mean_te_pp=-2.0, sd_te_pp=3.0, n_runs=50)])
        for design in (None, "unknown", float("nan")):
            candidate = effects.copy()
            if design is not None:
                candidate["design"] = design
            with self.assertRaises(ValueError):
                builder.add_holm_to_survival_battery(candidate)

    def test_duplicate_fixed_contrasts_are_rejected(self):
        row = dict(condition="A", design="fixed_mixed", tier="premium", mean_te_pp=-2.0, sd_te_pp=3.0, n_runs=50)
        with self.assertRaises(ValueError):
            builder.add_holm_to_survival_battery(pd.DataFrame([row, row]))

    def test_archived_expanded_suite_contains_82_fixed_contrasts(self):
        csv_path = builder.EXPANDED / "reviewer_suite_paired_treatment_effects.csv"
        if not csv_path.is_file():
            self.skipTest(f"Historical July results archive not checked into public repo: {csv_path}")
        effects = pd.read_csv(csv_path)
        actual = builder.add_holm_to_survival_battery(effects)
        self.assertEqual(len(actual), 82)
        self.assertTrue((actual.design == "fixed_mixed").all())
        # Two bit-identical saturation-verification probes are excluded from the unique Holm family (80 unique).
        self.assertTrue((actual.holm_family_n == 80).all())
        self.assertEqual(set(actual.loc[actual.p_holm_fixed.isna(), "condition"]),
                         {"DOSE_S1_FRONTIER_2X", "DOSE_S1_FRONTIER_MAXX"})
        self.assertEqual(int(((actual.mean_te_pp < 0) & actual.holm_significant_05).sum()), 76)
        self.assertEqual(set(actual.loc[~actual.holm_significant_05, "condition"]),
                         {"SHAM_AI_LABELS_FREE", "NO_INFORMATION_ADVANTAGE_FREE", "FRONTIER_EXEC_5X",
                          "DOSE_S1_FRONTIER_2X", "DOSE_S1_FRONTIER_MAXX"})


class R3FixedSurvivalAndStatsTests(unittest.TestCase):
    def test_r3_t_pvalue_zero_effect_zero_sd_is_one(self):
        p = r3_builder.t_pvalue(
            pd.Series([0.0, -2.5, 0.0, -1.0, -1.0, -1.0]),
            pd.Series([0.0, 0.0, 1.2, float("nan"), -0.5, 1.0]),
            pd.Series([50, 50, 50, 50, 50, 1]),
        )
        self.assertAlmostEqual(float(p[0]), 1.0, places=12)
        self.assertAlmostEqual(float(p[1]), 0.0, places=12)
        self.assertAlmostEqual(float(p[2]), 1.0, places=12)
        self.assertTrue(math.isnan(float(p[3])))
        self.assertTrue(math.isnan(float(p[4])))
        self.assertTrue(math.isnan(float(p[5])))

    def test_r3_holm_rejects_missing_sd(self):
        effects = pd.DataFrame([
            dict(condition="BAD", category="baseline", design="fixed_mixed", tier="premium",
                 mean_te_pp=-1.0, sd_te_pp=float("nan"), n_runs=50),
        ])
        with self.assertRaises(ValueError):
            r3_builder.add_holm_to_survival_battery(effects)

    def test_r3_holm_excludes_emergent_and_saturation_duplicates(self):
        effects = pd.DataFrame([
            dict(condition="BASELINE", category="baseline", design="fixed_mixed", tier="premium", mean_te_pp=-15.0, sd_te_pp=2.5, n_runs=50),
            dict(condition="NO_INFORMATION_ADVANTAGE_FREE", category="internal_validity_placebo", design="fixed_mixed", tier="premium", mean_te_pp=0.0, sd_te_pp=0.0, n_runs=50),
            dict(condition="DOSE_S1_FRONTIER_2X", category="saturation_verification", design="fixed_mixed", tier="premium", mean_te_pp=-10.0, sd_te_pp=2.5, n_runs=50),
            dict(condition="ADOPT_BASELINE", category="endogenous_adoption", design="emergent", tier="premium", mean_te_pp=-20.0, sd_te_pp=2.0, n_runs=50),
        ])
        actual = r3_builder.add_holm_to_survival_battery(effects).set_index("condition")
        self.assertEqual(set(actual.index), {"BASELINE", "NO_INFORMATION_ADVANTAGE_FREE", "DOSE_S1_FRONTIER_2X"})
        self.assertEqual(int(actual.loc["BASELINE", "holm_family_n"]), 2)
        self.assertAlmostEqual(float(actual.loc["NO_INFORMATION_ADVANTAGE_FREE", "p_holm_fixed"]), 1.0, places=12)
        self.assertFalse(bool(actual.loc["NO_INFORMATION_ADVANTAGE_FREE", "holm_significant_05"]))
        self.assertTrue(math.isnan(float(actual.loc["DOSE_S1_FRONTIER_2X", "p_holm_fixed"])))

    def test_ate_pure_python_student_t_matches_scipy(self):
        import importlib.util
        from unittest import mock
        from scipy import stats as st

        # Force scipy unavailability and load estimate_outcome_ates directly so
        # its own fallback _t_sf is exercised end-to-end.
        ate_path = Path(__file__).resolve().parents[1] / "scripts" / "estimate_outcome_ates.py"
        with mock.patch.dict(sys.modules, {"scipy": None, "scipy.stats": None}):
            spec = importlib.util.spec_from_file_location("_ate_noscipy", ate_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for df in (5, 19, 49):
                for t_val in (-2.01, 0.0, 0.5, 1.96, 2.01, 3.5):
                    expected = float(st.t.sf(t_val, df=df))
                    got = float(mod._t_sf(t_val, df))
                    self.assertAlmostEqual(got, expected, places=10)

    def test_ate_zero_se_ols_and_paired_consistent(self):
        rows = [
            dict(run_idx=r, tier=t, y=0.0)
            for r in (1, 2, 3)
            for t in ("none", "basic", "advanced", "premium")
            for _ in range(4)
        ]
        df = pd.DataFrame(rows)
        paired = ate_mod.paired_ate(df, "y")
        ols = ate_mod.ols_fe_cluster(df, "y")
        for t in ("basic", "advanced", "premium"):
            self.assertAlmostEqual(paired[t]["p"], 1.0, places=12)
            self.assertAlmostEqual(ols[t]["p"], 1.0, places=12)

    def test_ate_conditional_mean_realized_multiple_excludes_zero_investments(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            vp = run_dir / "venture_panel"
            vp.mkdir()
            rows = []
            for run_idx in (1, 2):
                for tier in ("none", "basic", "advanced", "premium"):
                    # Investor with 2 bets, mean_realized_multiple = 2.0 (none) or 3.0 (others)
                    rows.append(dict(
                        run_idx=run_idx, tier=tier, design="fixed_mixed",
                        wealth_valuation="zero_recovery_at_exit",
                        survived=1, n_hit_10x=0, n_investments=2,
                        mean_realized_multiple=(2.0 if tier == "none" else 3.0),
                    ))
                    # Non-investor with 0 bets and 0.0 placeholder
                    rows.append(dict(
                        run_idx=run_idx, tier=tier, design="fixed_mixed",
                        wealth_valuation="zero_recovery_at_exit",
                        survived=1, n_hit_10x=0, n_investments=0,
                        mean_realized_multiple=0.0,
                    ))
            pd.DataFrame(rows).to_csv(vp / "BASELINE_run01_venture.csv", index=False)
            df = ate_mod.load_panel(run_dir, "BASELINE")
            self.assertEqual(int(df.loc[df["n_investments"] == 0, "mean_realized_multiple"].notna().sum()), 0)
            paired = ate_mod.paired_ate(df, "mean_realized_multiple")
            self.assertAlmostEqual(paired["premium"]["mean_none"], 2.0, places=12)
            self.assertAlmostEqual(paired["premium"]["mean_treated"], 3.0, places=12)
            self.assertAlmostEqual(paired["premium"]["ate"], 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
