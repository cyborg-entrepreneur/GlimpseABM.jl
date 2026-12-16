#!/usr/bin/env python3
"""Build the versioned Round 3 ETP Results exhibits, tables, numbers registry,
and SHA-256 verification manifest exclusively from the validated Round 3 ARC run.

Single-RUN_TAG fail-closed contract:
  * RUN_TAG:          flux_r3_20261213_v2
  * CANONICAL_COMMIT: 82ac9826ec6ec2b69d9717e78d4e0bfae4b745bf
  * Zero legacy June/July files: even the choice-set overlap probe is read
    exclusively from the fresh 82ac982 run under ANALYSIS/choice_set_probe/.
  * Fails closed if any of the 5 run_provenance.csv files, 5 ARC validation
    reports, or seed_replay_verification.csv fails any check.

Canonical inputs (195 unique conditions x 50 paired markets = 9,750 unique simulations;
199 total suite cells including 4 cross-suite 50-seed anchor verifications):
  * expanded suite:           86 fixed-tier + 1 emergent = 87 conditions x 50
  * endogenous-adoption:      14 conditions x 50
  * capacity-identification:  33 cells x 50
  * exploratory post hoc:     9 conditions x 50
  * strategic anticipation:   33 Round 3 tool-symmetry cells x 50
  * three-level GPS & adopt:  23 cells x 50 (19 unique new + 4 exact ARC anchors)

Outputs:
  * manuscript/figures/results_r3_remediated_20261213/   (6 main + 4 appendix figures, 300-dpi PNG + PDF)
  * manuscript/generated/results_r3_remediated_20261213/ (11 editable tables + CSVs + registry + manifest)
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import t as student_t


HERE = Path(__file__).resolve()
JULIA_DIR = HERE.parents[1]
PROJECT = JULIA_DIR.parents[1]
MANUSCRIPT = PROJECT / "manuscript"
RESULTS = JULIA_DIR / "results"

RUN_TAG = "flux_r3_20261213_v2"
CANONICAL_COMMIT = "82ac9826ec6ec2b69d9717e78d4e0bfae4b745bf"
PACKAGE_TAG = "results_r3_remediated_20261213"

EXPANDED = RESULTS / f"reviewer_robustness_flux_r3_{RUN_TAG}"
ADOPTION = RESULTS / f"reviewer_adoption_flux_r3_{RUN_TAG}"
CAPACITY = RESULTS / f"capacity_identification_flux_r3_{RUN_TAG}"
POSTHOC = RESULTS / f"posthoc_strategic_flux_r3_{RUN_TAG}"
STRATEGIC = RESULTS / f"strategic_anticipation_flux_r3_{RUN_TAG}"
THIRD_ORDER_GPS = RESULTS / f"third_order_gps_flux_r3_{RUN_TAG}"
ANALYSIS = RESULTS / f"flux_r3_arc_analysis_{RUN_TAG}"
CHOICE_PROBE = ANALYSIS / "choice_set_probe"

FIGDIR = MANUSCRIPT / "figures" / PACKAGE_TAG
GENDIR = MANUSCRIPT / "generated" / PACKAGE_TAG

SKILL = Path(
    os.environ.get(
        "TOWNSEND_VIZ_STYLE_DIR",
        Path.home() / "workflow" / "skills" / "scholarly-visualization" / "scripts",
    )
)
if not (SKILL / "townsend_viz_style.py").exists():
    raise RuntimeError("townsend_viz_style.py is required; set TOWNSEND_VIZ_STYLE_DIR")
sys.path.insert(0, str(SKILL))
import townsend_viz_style as tv  # noqa: E402


VENUE = "etp"
ARTWORK = "combination"
FORMATS = ["png", "pdf"]
TIERS = ["none", "basic", "advanced", "premium"]
AI_TIERS = ["basic", "advanced", "premium"]
TLAB = {"none": "No AI", "basic": "Basic", "advanced": "Advanced", "premium": "Frontier"}
TCOL = tv.TIER_COLORS
TSTY = tv.TIER_STYLES
FOCAL = TSTY["premium"]["color"]
EMPH = tv.EMPHASIS
REF = tv.REF_LINE
ERRBAR = tv.ERRBAR
CONNECT = tv.CONNECT

FIGDIR.mkdir(parents=True, exist_ok=True)
GENDIR.mkdir(parents=True, exist_ok=True)
tv.apply_matplotlib_style()


def require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


PROVENANCE_FILES = {
    "expanded": EXPANDED / "run_provenance.csv",
    "adoption": ADOPTION / "run_provenance.csv",
    "capacity": CAPACITY / "run_provenance.csv",
    "strategic_posthoc": POSTHOC / "run_provenance.csv",
    "strategic_anticipation": STRATEGIC / "run_provenance.csv",
}

SOURCE_FILES = [
    EXPANDED / "run_provenance.csv",
    EXPANDED / "reviewer_suite_manifest.csv",
    EXPANDED / "reviewer_suite_effective_config.csv",
    EXPANDED / "reviewer_suite_per_run.csv",
    EXPANDED / "reviewer_suite_summary.csv",
    EXPANDED / "reviewer_suite_paired_treatment_effects.csv",
    EXPANDED / "reviewer_suite_paired_outcome_effects.csv",
    EXPANDED / "ates_BASELINE.csv",
    EXPANDED / "baseline_permutation_summary.csv",
    ADOPTION / "run_provenance.csv",
    ADOPTION / "reviewer_suite_manifest.csv",
    ADOPTION / "reviewer_suite_per_run.csv",
    ADOPTION / "reviewer_suite_summary.csv",
    ADOPTION / "reviewer_suite_paired_treatment_effects.csv",
    ADOPTION / "reviewer_suite_paired_outcome_effects.csv",
    CAPACITY / "run_provenance.csv",
    CAPACITY / "capacity_identification_manifest.csv",
    CAPACITY / "capacity_identification_summary.csv",
    POSTHOC / "run_provenance.csv",
    POSTHOC / "posthoc_condition_manifest.csv",
    POSTHOC / "posthoc_paired_effects.csv",
    STRATEGIC / "run_provenance.csv",
    STRATEGIC / "strategic_anticipation_manifest.csv",
    STRATEGIC / "strategic_anticipation_per_run.csv",
    ANALYSIS / "provenance_validation.csv",
    ANALYSIS / "seed_replay_verification.csv",
    ANALYSIS / "core" / "validation_checks.csv",
    ANALYSIS / "core" / "baseline_causal_chain.csv",
    ANALYSIS / "core" / "frontier_effects_all.csv",
    ANALYSIS / "performativity" / "performative_paired_outcomes.csv",
    ANALYSIS / "performativity" / "performative_vs_baseline_paired_deltas.csv",
    ANALYSIS / "performativity" / "performative_validation_checks.csv",
    ANALYSIS / "strategic_posthoc" / "posthoc_frontier_paired_effects.csv",
    ANALYSIS / "strategic_posthoc" / "posthoc_strategic_validation_checks.csv",
    ANALYSIS / "strategic_anticipation" / "strategic_anticipation_summary.csv",
    ANALYSIS / "strategic_anticipation" / "strategic_anticipation_tier_levels.csv",
    ANALYSIS / "strategic_anticipation" / "strategic_anticipation_validation.csv",
    CHOICE_PROBE / "choice_set_overlap_summary_p11.csv",
    CHOICE_PROBE / "choice_set_composition_p11.csv",
    THIRD_ORDER_GPS / "run_provenance.csv",
    THIRD_ORDER_GPS / "third_order_gps_per_run.csv",
    THIRD_ORDER_GPS / "third_order_gps_summary.csv",
    THIRD_ORDER_GPS / "third_order_gps_validation.csv",
]


def z_ci(mean: float, sd: float, n: int, scale: float = 1.0) -> tuple[float, float, float]:
    mean *= scale
    se = sd / math.sqrt(n) * scale
    return mean, mean - 1.96 * se, mean + 1.96 * se


def sample_ci(values: pd.Series, scale: float = 1.0) -> tuple[float, float, float]:
    values = values.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(values) < 2:
        raise ValueError("at least two finite values are required")
    return z_ci(float(values.mean()), float(values.std(ddof=1)), len(values), scale=scale)


def paired_ci(a: pd.Series, b: pd.Series, scale: float = 1.0) -> tuple[float, float, float, int]:
    matched = a.rename("a").to_frame().join(b.rename("b"), how="inner").dropna()
    effect = (matched["a"] - matched["b"]) * scale
    mean, lo, hi = sample_ci(effect)
    return mean, lo, hi, len(effect)


def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def t_pvalue(mean: pd.Series, sd: pd.Series, n: pd.Series) -> np.ndarray:
    m_raw = pd.to_numeric(mean, errors="coerce").to_numpy(dtype=float)
    s_raw = pd.to_numeric(sd, errors="coerce").to_numpy(dtype=float)
    n_raw = pd.to_numeric(n, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(m_raw), np.nan, dtype=float)
    valid = (
        np.isfinite(m_raw)
        & np.isfinite(s_raw)
        & (s_raw >= 0.0)
        & np.isfinite(n_raw)
        & (n_raw >= 2.0)
        & (n_raw == np.floor(n_raw))
    )
    if not np.any(valid):
        return out
    m = np.abs(m_raw[valid])
    se = s_raw[valid] / np.sqrt(n_raw[valid])
    df = n_raw[valid].astype(int) - 1
    stat = np.zeros(len(m), dtype=float)
    nz_se = se > 0.0
    stat[nz_se] = m[nz_se] / se[nz_se]
    stat[(~nz_se) & (m > 0.0)] = np.inf
    out[valid] = 2.0 * student_t.sf(stat, df)
    return out


def fmt_p(value: float) -> str:
    if not math.isfinite(value):
        return "—"
    if value < 0.001:
        return "< .001"
    return f"{value:.3f}".lstrip("0")


def fmt_ci(mean: float, lo: float, hi: float, digits: int = 1, signed: bool = False) -> str:
    def number(value: float, force_sign: bool = False) -> str:
        if round(float(value), digits) == 0:
            value = 0.0
        return f"{value:+.{digits}f}" if force_sign and value != 0 else f"{value:.{digits}f}"

    return f"{number(mean, signed)} [{number(lo)}, {number(hi)}]"


def clean(ax) -> None:
    tv.tufte_ax(ax)


def panel(ax, letter: str) -> None:
    tv.panel_letter(ax, letter)


def save_figure(
    fig,
    stem: str,
    *,
    claim: str,
    source: str,
    caption: str,
    alt: str,
    uncertainty: str,
    styles: Mapping[str, Mapping[str, object]] | None = None,
) -> None:
    tv.save_figure(
        fig,
        stem,
        FIGDIR,
        venue=VENUE,
        artwork_kind=ARTWORK,
        formats=FORMATS,
        dpi=300,
        series_styles=styles,
        metadata={
            "claim": claim,
            "source": source,
            "caption": caption,
            "alt_text": alt,
            "uncertainty": uncertainty,
        },
    )


def validate_inputs() -> dict[str, object]:
    for path in SOURCE_FILES:
        require(path)
    ledger_files = sorted((EXPANDED / "venture_panel").glob("BASELINE_run*_ledger.csv"))
    if len(ledger_files) != 50:
        raise AssertionError(f"expected 50 baseline ledgers, found {len(ledger_files)}")

    # Direct fail-closed provenance check on all 5 raw suite run_provenance.csv files
    for suite_name, prov_path in PROVENANCE_FILES.items():
        with prov_path.open(newline="") as fh:
            kv = {r["parameter"]: r["value"] for r in csv.DictReader(fh)}
        if kv.get("RUN_TAG") != RUN_TAG:
            raise AssertionError(f"{suite_name}: RUN_TAG={kv.get('RUN_TAG')} != {RUN_TAG}")
        if kv.get("SUBMISSION_GIT_COMMIT") != CANONICAL_COMMIT:
            raise AssertionError(f"{suite_name}: SUBMISSION_GIT_COMMIT mismatch")
        if kv.get("git_commit") != CANONICAL_COMMIT:
            raise AssertionError(f"{suite_name}: runtime git_commit={kv.get('git_commit')} != {CANONICAL_COMMIT}")
        if kv.get("git_code_dirty") != "false":
            raise AssertionError(f"{suite_name}: runtime git_code_dirty={kv.get('git_code_dirty')} != false")

    exp_manifest = pd.read_csv(EXPANDED / "reviewer_suite_manifest.csv")
    ado_manifest = pd.read_csv(ADOPTION / "reviewer_suite_manifest.csv")
    cap_manifest = pd.read_csv(CAPACITY / "capacity_identification_manifest.csv")
    post_manifest = pd.read_csv(POSTHOC / "posthoc_condition_manifest.csv")
    strat_manifest = pd.read_csv(STRATEGIC / "strategic_anticipation_manifest.csv")
    expected = [
        ("expanded", exp_manifest, 87),
        ("adoption", ado_manifest, 14),
        ("capacity", cap_manifest, 33),
        ("posthoc", post_manifest, 9),
        ("strategic_anticipation", strat_manifest, 33),
    ]
    for label, frame, count in expected:
        if len(frame) != count:
            raise AssertionError(f"{label}: expected {count} design cells, found {len(frame)}")

    for suite, path, condition_col in [
        ("expanded", EXPANDED / "reviewer_suite_per_run.csv", "condition"),
        ("adoption", ADOPTION / "reviewer_suite_per_run.csv", "condition"),
        ("strategic_anticipation", STRATEGIC / "strategic_anticipation_per_run.csv", "condition"),
    ]:
        d = pd.read_csv(path, usecols=[condition_col, "tier", "run_idx"])
        counts = d.groupby([condition_col, "tier"])["run_idx"].nunique()
        if not (counts == 50).all():
            raise AssertionError(f"{suite}: not every condition-tier cell contains 50 paired runs")

    for label, path, min_rows in [
        ("core", ANALYSIS / "core" / "validation_checks.csv", 1),
        ("performativity", ANALYSIS / "performativity" / "performative_validation_checks.csv", 1),
        ("posthoc", ANALYSIS / "strategic_posthoc" / "posthoc_strategic_validation_checks.csv", 1),
        ("strategic_anticipation", ANALYSIS / "strategic_anticipation" / "strategic_anticipation_validation.csv", 6),
        ("third_order_gps", THIRD_ORDER_GPS / "third_order_gps_validation.csv", 8),
        ("provenance", ANALYSIS / "provenance_validation.csv", 72),
        ("seed_replay", ANALYSIS / "seed_replay_verification.csv", 88),
    ]:
        d = pd.read_csv(path)
        if len(d) < min_rows:
            raise AssertionError(f"{label}: expected at least {min_rows} validation rows in {path.name}, found {len(d)}")
        status_col = next((c for c in d.columns if c.lower() in {"status", "result", "passed", "pass"}), None)
        if status_col is None:
            raise AssertionError(f"{label}: cannot locate status column in {path.name}")
        values = d[status_col].astype(str).str.lower().str.strip()
        okay = values.isin({"pass", "passed", "true", "1"})
        if not okay.all():
            raise AssertionError(f"{label}: failed production validation rows: {d.loc[~okay].to_dict('records')}")

    # Cross-suite identity check: BASELINE (expanded) == CANONICAL_IK (capacity) == BASE_SB_C0 (strategic)
    effects = pd.read_csv(EXPANDED / "reviewer_suite_paired_treatment_effects.csv")
    outcomes = pd.read_csv(EXPANDED / "reviewer_suite_paired_outcome_effects.csv")
    surv = outcomes[(outcomes["tier"] == "premium") & (outcomes["outcome"] == "five_year_survival")]
    te = effects[effects["tier"] == "premium"]
    cross = te[["condition", "mean_te_pp", "ci95_low_pp", "ci95_high_pp"]].merge(
        surv[["condition", "mean_effect", "ci95_low", "ci95_high"]], on="condition", validate="one_to_one"
    )
    if not np.allclose(cross["mean_te_pp"], cross["mean_effect"], atol=1e-10, rtol=0):
        raise AssertionError("survival effect mismatch between treatment and multivariate exports")
    if not np.allclose(cross["ci95_low_pp"], cross["ci95_low"], atol=1e-10, rtol=0):
        raise AssertionError("survival lower-CI mismatch between production exports")

    baseline_pp = float(te.loc[te["condition"] == "BASELINE", "mean_te_pp"].iloc[0])
    cap_sum = pd.read_csv(CAPACITY / "capacity_identification_summary.csv")
    canon_pp = float(cap_sum.loc[cap_sum["cell"] == "CANONICAL_IK", "frontier_effect_pp"].iloc[0])
    strat_sum = pd.read_csv(ANALYSIS / "strategic_anticipation" / "strategic_anticipation_summary.csv")
    base_sb_c0_pp = float(strat_sum.loc[strat_sum["condition"] == "BASE_SB_C0", "surv_pn"].iloc[0])
    if not (math.isclose(baseline_pp, canon_pp, abs_tol=1e-9) and math.isclose(baseline_pp, base_sb_c0_pp, abs_tol=1e-9)):
        raise AssertionError(
            f"Cross-suite canonical baseline mismatch: expanded={baseline_pp}, capacity={canon_pp}, strategic={base_sb_c0_pp}"
        )

    # Core Suite #6 (Three-Level GPS & Adoption) fail-closed provenance & anchor cross-check
    with (THIRD_ORDER_GPS / "run_provenance.csv").open(newline="") as fh:
        gps_kv = {r["parameter"]: r["value"] for r in csv.DictReader(fh)}
    if gps_kv.get("run_tag") != RUN_TAG:
        raise AssertionError(f"third_order_gps: run_tag={gps_kv.get('run_tag')} != {RUN_TAG}")
    if gps_kv.get("src_last_commit") != CANONICAL_COMMIT:
        raise AssertionError(f"third_order_gps: src_last_commit={gps_kv.get('src_last_commit')} != {CANONICAL_COMMIT}")
    if gps_kv.get("src_dirty") != "false":
        raise AssertionError(f"third_order_gps: src_dirty={gps_kv.get('src_dirty')} != false")
    if int(gps_kv.get("n_runs", "0")) != 50 or int(gps_kv.get("n_cells", "0")) != 23:
        raise AssertionError(f"third_order_gps: expected 23 cells x 50 runs, got {gps_kv}")
    if float(gps_kv.get("anchor_replay_max_surv_diff", "1.0")) != 0.0:
        raise AssertionError(f"third_order_gps: anchor_replay_max_surv_diff != 0: {gps_kv}")
    gps_raw = pd.read_csv(THIRD_ORDER_GPS / "third_order_gps_per_run.csv")
    gps_sum = pd.read_csv(THIRD_ORDER_GPS / "third_order_gps_summary.csv").set_index("condition")
    if len(gps_sum) != 23 or len(gps_raw) != 23 * 50:
        raise AssertionError(f"third_order_gps: expected 23 summary / 1150 raw rows, got {len(gps_sum)} / {len(gps_raw)}")
    strat_idx = strat_sum.set_index("condition")
    for gps_c, sa_c in [
        ("DIFF_25_FRONTIER_ONLY_SELF", "REAL_NF_DIAG_C3_FRONTIER_ONLY"),
        ("DIFF_100_ALL_TIERS", "REAL_NF_C8"),
        ("SHARE_STRAT_F25", "REAL_NF_C8FH"),
        ("SHARE_REACT_F25", "BASE_SB_C0"),
    ]:
        if not math.isclose(float(gps_sum.loc[gps_c, "surv_pn_pp"]), float(strat_idx.loc[sa_c, "surv_pn"]), abs_tol=1e-9):
            raise AssertionError(f"third_order_gps anchor mismatch {gps_c} vs {sa_c}")

    replay = pd.read_csv(ANALYSIS / "seed_replay_verification.csv")
    required_replay_suites = {"expanded", "adoption", "capacity", "strategic_posthoc", "strategic_anticipation"}
    obs_replay_suites = set(replay["suite"].astype(str).unique())
    if obs_replay_suites != required_replay_suites:
        raise AssertionError(
            f"seed_replay: expected 5 suites {sorted(required_replay_suites)}, got {sorted(obs_replay_suites)}"
        )
    for col in ("runtime_commit", "git_code_dirty", "diagnostic_mode"):
        if col not in replay.columns:
            raise AssertionError(f"seed_replay: missing provenance column {col!r} in seed_replay_verification.csv")
    if not (replay["runtime_commit"].astype(str) == CANONICAL_COMMIT).all():
        raise AssertionError("seed_replay: runtime_commit mismatch against CANONICAL_COMMIT")
    if not (replay["git_code_dirty"].astype(str).str.lower() == "false").all():
        raise AssertionError("seed_replay: local working tree had dirty code during replay")
    if not (replay["diagnostic_mode"].astype(str).str.lower() == "false").all():
        raise AssertionError("seed_replay: diagnostic_mode receipt cannot be used for canonical production build")
    return {
        "run_tag": RUN_TAG,
        "canonical_commit": CANONICAL_COMMIT,
        "expanded_conditions": len(exp_manifest),
        "expanded_fixed_conditions": int((exp_manifest.design == "fixed_mixed").sum()),
        "expanded_emergent_conditions": int((exp_manifest.design == "emergent").sum()),
        "adoption_conditions": len(ado_manifest),
        "capacity_cells": len(cap_manifest),
        "posthoc_conditions": len(post_manifest),
        "strategic_anticipation_conditions": len(strat_manifest),
        "third_order_gps_conditions": len(gps_sum),
        "third_order_gps_unique_new_conditions": 19,
        "third_order_gps_anchor_conditions": 4,
        "paired_markets_per_cell": 50,
        "total_simulated_markets": 50 * (87 + 14 + 33 + 9 + 33 + 19),
        "total_suite_cell_runs": 50 * (87 + 14 + 33 + 9 + 33 + 23),
        "baseline_frontier_survival_effect_pp": baseline_pp,
        "cross_suite_baseline_exact_match": True,
        "third_order_gps_anchor_exact_match": True,
        "seed_replay_checks_passed": int((replay["status"] == "pass").sum()),
        "seed_replay_checks_total": len(replay),
        "seed_replay_max_surv_diff": float(replay.loc[replay["metric"].str.contains("surv"), "abs_diff"].max()),
        "ledger_files": len(ledger_files),
    }


def load_ledger() -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(glob.glob(str(EXPANDED / "venture_panel" / "BASELINE_run*_ledger.csv")))
    led = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    led = led[(led["latent"] > 0) & (led["realized"] >= 0)].copy()
    top_cut = led["latent"].quantile(0.90)
    q75 = led["latent"].quantile(0.75)
    led["is_top"] = led["latent"] >= top_cut
    led["is_created"] = led["is_created"].astype(bool)
    led["self_created"] = led["self_created"].astype(bool)

    per_run = (
        led.groupby(["run_idx", "tier"], observed=True)
        .agg(
            matured_investments=("latent", "size"),
            sight_pct=("is_top", "mean"),
            realized_return=("realized", "mean"),
            ledger_crowding=("crowding", "mean"),
            created_share=("is_created", "mean"),
            self_created_share=("self_created", "mean"),
        )
        .reset_index()
    )
    concentration = []
    for (run_idx, tier), d in led.groupby(["run_idx", "tier"], observed=True):
        by_opp = d.groupby(["capacity", "latent"]).size().sort_values(ascending=False)
        concentration.append(
            {"run_idx": run_idx, "tier": tier, "top5_share": by_opp.head(5).sum() / len(d)}
        )
    per_run = per_run.merge(pd.DataFrame(concentration), on=["run_idx", "tier"], validate="one_to_one")
    topq = (
        led[led["latent"] >= q75]
        .groupby(["run_idx", "tier"], observed=True)["realized"]
        .mean()
        .rename("top_quartile_realized_return")
        .reset_index()
    )
    per_run = per_run.merge(topq, on=["run_idx", "tier"], how="left", validate="one_to_one")
    return led, per_run


def ledger_summary(per_run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tier in TIERS:
        d = per_run[per_run["tier"] == tier]
        for metric, scale in [
            ("sight_pct", 100.0), ("realized_return", 1.0), ("ledger_crowding", 1.0),
            ("created_share", 100.0), ("self_created_share", 100.0),
            ("top5_share", 100.0), ("top_quartile_realized_return", 1.0),
        ]:
            mean, lo, hi = sample_ci(d[metric], scale=scale)
            rows.append({"tier": tier, "metric": metric, "mean": mean, "ci95_low": lo, "ci95_high": hi,
                         "n_runs": len(d)})
    return pd.DataFrame(rows)


def load_fixed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(EXPANDED / "reviewer_suite_summary.csv")
    per_run_cols = [
        "condition", "run_idx", "tier", "survival_rate", "mean_net_worth",
        "matured_investment_count", "mean_capacity_saturation_at_maturity",
        "mean_post_commitment_rival_capacity_ratio", "mean_crowding_return_multiplier",
        "mean_realized_latent_capture", "combinations_per_agent",
    ]
    per_run = pd.read_csv(EXPANDED / "reviewer_suite_per_run.csv", usecols=per_run_cols)
    effects = pd.read_csv(EXPANDED / "reviewer_suite_paired_treatment_effects.csv")
    outcome_effects = pd.read_csv(EXPANDED / "reviewer_suite_paired_outcome_effects.csv")
    return summary, per_run, effects, outcome_effects


def add_holm_to_ates(ates: pd.DataFrame) -> pd.DataFrame:
    family = {
        "survived": "survival", "survival_rounds": "survival",
        "wealth_multiple": "economic", "net_worth_multiple": "economic", "net_worth": "economic",
        "value_capture_mean": "economic", "mean_realized_multiple": "economic",
        "max_realized_multiple": "economic", "any_hit_10x": "economic", "overall_roic": "economic",
        "invest_roic": "economic", "n_investments": "economic",
        "innovation_count": "innovation", "innovation_success_count": "innovation",
        "innovation_hit_rate": "innovation", "innovate_roic": "innovation",
        "mean_innovation_quality": "innovation", "mean_innovation_novelty": "innovation",
        "new_combinations_created": "innovation", "niches_discovered": "innovation",
    }
    d = ates.copy()
    d["outcome_family"] = d["outcome"].map(family)
    if d["outcome_family"].isna().any():
        raise AssertionError(f"unmapped ATE outcomes: {d.loc[d.outcome_family.isna(), 'outcome'].unique()}")
    d["p_holm_family"] = np.nan
    for _, g in d.groupby("outcome_family"):
        d.loc[g.index, "p_holm_family"] = holm_adjust(g["p_paired"].fillna(1.0).to_numpy())
    return d


SATURATION_VERIFICATION_DUPLICATES = {
    "DOSE_S1_FRONTIER_2X",
    "DOSE_S1_FRONTIER_MAXX",
}


def add_holm_to_survival_battery(effects: pd.DataFrame) -> pd.DataFrame:
    if "design" not in effects or effects.design.isna().any():
        raise ValueError("Survival contrasts require explicit design metadata")
    if not effects.design.isin({"fixed_mixed", "emergent"}).all():
        raise ValueError("Unknown experimental design in survival contrasts")
    if (effects.groupby("condition").design.nunique() != 1).any():
        raise ValueError("A condition cannot mix experimental designs")
    d = effects[(effects["tier"] == "premium") & (effects["design"] == "fixed_mixed")].copy()
    if d.condition.duplicated().any():
        raise ValueError("Duplicate fixed-tier survival contrasts")
    d["p_t"] = t_pvalue(d["mean_te_pp"], d["sd_te_pp"], d["n_runs"])
    is_sat_dup = d["condition"].isin(SATURATION_VERIFICATION_DUPLICATES)
    if "category" in d.columns:
        is_sat_dup = is_sat_dup | (d["category"] == "saturation_verification")
    d["saturation_verification_duplicate"] = is_sat_dup
    d["p_holm_fixed"] = np.nan
    unique_mask = ~is_sat_dup
    if not np.isfinite(d.loc[unique_mask, "p_t"].to_numpy()).all():
        raise ValueError("Non-finite p_t in fixed-tier survival battery (invalid mean, sd, or n_runs)")
    d.loc[unique_mask, "p_holm_fixed"] = holm_adjust(d.loc[unique_mask, "p_t"].to_numpy())
    d["holm_family_n"] = int(unique_mask.sum())
    d["holm_significant_05"] = d["p_holm_fixed"] < 0.05
    return d


def main_figure_1(summary: pd.DataFrame, led_summary: pd.DataFrame) -> None:
    metrics = [
        ("sight_pct", "Top-decile latent selection (%)", "Foresight rises", 1),
        ("realized_return", "Realized return (×)", "Yield does not", 3),
        ("survival", "Five-year survival (%)", "Survival falls", 1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.45), gridspec_kw={"wspace": 0.50})
    x = np.arange(4)
    values_for_alt: dict[str, list[float]] = {}
    for j, (key, ylabel, title, digits) in enumerate(metrics):
        ax = axes[j]
        if key == "survival":
            d = summary[summary["condition"] == "BASELINE"].set_index("tier").reindex(TIERS)
            mean = d["survival_mean"].to_numpy() * 100
            err = 1.96 * d["survival_sd"].to_numpy() / np.sqrt(d["n_runs"].to_numpy()) * 100
            lo, hi = mean - err, mean + err
        else:
            d = led_summary[led_summary["metric"] == key].set_index("tier").reindex(TIERS)
            mean = d["mean"].to_numpy(); lo = d["ci95_low"].to_numpy(); hi = d["ci95_high"].to_numpy()
        values_for_alt[key] = mean.tolist()
        ax.axhline(mean[0], color=REF, lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.plot(x, mean, color=CONNECT, lw=1.2, zorder=2)
        for i, tier in enumerate(TIERS):
            st = TSTY[tier]
            ax.errorbar(
                x[i], mean[i], yerr=[[mean[i] - lo[i]], [hi[i] - mean[i]]], fmt=st["marker"],
                ms=st["markersize"], color=st["color"], mfc=st["color"], mec="white", mew=0.7,
                ecolor=ERRBAR, elinewidth=0.8, capsize=2.5, zorder=3,
            )
            ax.annotate(f"{mean[i]:.{digits}f}", (x[i], mean[i]), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=7.2, color=st["color"], fontweight="bold" if tier == "premium" else None)
        ax.set_xticks(x); ax.set_xticklabels([TLAB[t] for t in TIERS], rotation=25, ha="right")
        ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=9.2)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.16 * (y1 - y0))
        clean(ax); panel(ax, chr(ord("a") + j))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    save_figure(
        fig,
        "fig1_baseline_paradox",
        claim="Frontier AI raises ex ante selection of high-latent-value opportunities while lowering realized investment yield and five-year survival.",
        source=f"{EXPANDED.name}: 50 BASELINE venture ledgers and reviewer_suite_summary.csv ({RUN_TAG}).",
        caption=("Figure 1. The paradox of future knowledge in the fixed-tier baseline. Panels report (a) the share of "
                 "matured investments above the pooled 90th percentile of latent value, (b) realized return per matured "
                 "investment, and (c) five-year survival. Points are tier means across 50 paired markets. Whiskers are "
                 "95% confidence intervals across markets; dotted lines mark the no-AI mean."),
        alt=("Three tier-gradient panels. Top-decile selection rises from "
             f"{values_for_alt['sight_pct'][0]:.1f}% for No AI to {values_for_alt['sight_pct'][3]:.1f}% for Frontier, "
             f"while realized return moves from {values_for_alt['realized_return'][0]:.3f}x to "
             f"{values_for_alt['realized_return'][3]:.3f}x and survival falls from "
             f"{values_for_alt['survival'][0]:.1f}% to {values_for_alt['survival'][3]:.1f}%."),
        uncertainty="95% normal intervals across 50 paired markets; ledger metrics are first aggregated within run and tier.",
        styles=TSTY,
    )


CHANNEL_SPECS = [
    ("innovation_count", "Innovation attempts", "per founder", 1.0),
    ("innovation_success_count", "Successful innovations", "per founder", 1.0),
    ("innovation_hit_rate", "Innovation hit rate", "percentage points", 100.0),
    ("innovate_roic", "R&D return", "return per $", 1.0),
    ("invest_roic", "Investment return", "return per $", 1.0),
    ("value_capture_mean", "Value capture", "realized / latent", 1.0),
    ("wealth_multiple", "Wealth multiple", "× initial equity", 1.0),
    ("survived", "Five-year survival", "percentage points", 100.0),
]


def main_figure_2(ates: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(7.5, 5.0), gridspec_kw={"hspace": 0.58, "wspace": 0.52})
    x = np.arange(3)
    for idx, (outcome, title, unit, scale) in enumerate(CHANNEL_SPECS):
        ax = axes.flat[idx]
        d = ates[ates["outcome"] == outcome].set_index("tier").reindex(AI_TIERS)
        mean = d["ate_paired"].to_numpy() * scale
        err = d["se_paired"].to_numpy() * 1.96 * scale
        ax.axhline(0, color=REF, lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.plot(x, mean, color=CONNECT, lw=1.2, zorder=2)
        for i, tier in enumerate(AI_TIERS):
            st = TSTY[tier]
            ax.errorbar(x[i], mean[i], yerr=err[i], fmt=st["marker"], ms=st["markersize"],
                        color=st["color"], mfc=st["color"], mec="white", mew=0.7,
                        ecolor=ERRBAR, elinewidth=0.8, capsize=2.2, zorder=3)
        ax.set_xticks(x)
        if idx >= 4:
            ax.set_xticklabels(["Basic", "Advanced", "Frontier"], rotation=28, ha="right", fontsize=7.2)
        else:
            ax.set_xticklabels([])
        ax.set_title(f"{title}\n({unit})", loc="left", fontsize=7.8, pad=2)
        clean(ax); ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
    fig.text(0.5, 0.975, "(a) Innovation channel: first-order gains strengthen with capability",
             ha="center", va="top", fontsize=9.5, fontweight="bold")
    fig.text(0.5, 0.495, "(b) Market channel: middle-tier gains collapse at the frontier",
             ha="center", va="top", fontsize=9.5, fontweight="bold")
    save_figure(
        fig,
        "fig2_channel_split",
        claim="The same tier assignment improves innovation-channel outcomes with capability but reverses sharply at the frontier on market-mediated outcomes.",
        source=f"{EXPANDED.name}/ates_BASELINE.csv (paired estimates, 50 markets, {RUN_TAG}).",
        caption=("Figure 2. The same treatment produces opposite gradients across channels. Panel (a) reports paired "
                 "effects versus no AI for four innovation outcomes. Panel (b) reports paired effects for four "
                 "market-mediated outcomes. Points are paired within-market means and whiskers are 95% confidence "
                 "intervals over 50 paired markets. Hit rate, R&D return, investment return, and value capture are "
                 "conditional channel summaries and are descriptive rather than clean average treatment effects."),
        alt=("Eight small-multiple tier gradients. Innovation attempts, successes, hit rate, and R&D return rise toward "
             "Frontier. Investment return, value capture, wealth multiple, and survival fall sharply at Frontier."),
        uncertainty="Paired 95% normal intervals over 50 markets for each AI tier minus the no-AI tier.",
        styles={tier: TSTY[tier] for tier in AI_TIERS},
    )


ROBUSTNESS_GROUPS = {
    "Rival explanations, remediated ablations, and adaptive responses": [
        ("HEAVY_TAIL_RETURNS_LINEAR", "Uncapped linear returns"),
        ("FRONTIER_PUBLIC_OMNISCIENCE", "Near-omniscient public coverage"),
        ("FRONTIER_REASONING_NO_ERROR", "Near-error-free frontier reasoning"),
        ("NO_AI_ERRORS", "No hallucination/overconfidence"),
        ("NO_FORECAST_MISS_LEARNING", "No forecast-miss learning"),
        ("FRONTIER_STRATEGY_COMPOSITE", "Frontier strategy composite"),
        ("NO_COMPETITION_OPCOST", "No competitive burn surcharge"),
        ("OPEN_ACTION_PIVOT", "Focal-I/K mid-horizon pivot"),
        ("SCARCITY_CEILING_HARD", "Hard scarcity ceiling"),
        ("WEALTH_SCALED_COMPUTE", "Wealth-scaled compute"),
        ("FREE_AI", "Free AI"),
        ("NO_CROWDING", "No crowding"),
        ("NO_INFORMATION_ADVANTAGE_FREE", "No information advantage"),
        ("SHAM_AI_LABELS_FREE", "Labels-only placebo"),
    ],
    "Appropriation and boundary conditions": [
        ("BASELINE", "Canonical baseline"),
        ("CAPACITY_AWARE_SELECTION", "Capacity-aware selection"),
        ("FRONTIER_EXEC_1_5X", "Execution moat 1.5×"),
        ("FRONTIER_EXEC_2X", "Execution moat 2×"),
        ("FRONTIER_EXEC_3X", "Execution moat 3×"),
        ("FRONTIER_EXEC_5X", "Execution moat 5×"),
        ("ALL_FAVORABLE_TO_FRONTIER", "All frontier-favorable dials"),
    ],
}


def main_figure_3(battery: pd.DataFrame) -> None:
    lookup = battery.set_index("condition")
    fig, axes = plt.subplots(
        2, 1, figsize=(7.5, 7.8), sharex=True,
        gridspec_kw={"height_ratios": [1.85, 1.0]},
    )
    fig.subplots_adjust(left=0.365, right=0.985, bottom=0.08, top=0.95, hspace=0.35)
    baseline = lookup.loc["BASELINE"]
    placebos = {"SHAM_AI_LABELS_FREE", "NO_INFORMATION_ADVANTAGE_FREE"}
    xmin, xmax = 0.0, 0.0
    for j, (title, configured) in enumerate(ROBUSTNESS_GROUPS.items()):
        ax = axes[j]
        rows = [(key, label, lookup.loc[key]) for key, label in configured]
        rows = sorted(rows, key=lambda item: float(item[2].mean_te_pp))
        y = np.arange(len(rows))
        ax.axvspan(float(baseline.ci95_low_pp), float(baseline.ci95_high_pp), color=EMPH, alpha=0.12, zorder=0)
        ax.axvline(float(baseline.mean_te_pp), color=EMPH, lw=1.0, ls="--", zorder=1)
        ax.axvline(0, color=REF, lw=0.8, ls=(0, (2, 2)), zorder=1)
        for yi, (condition, _, row) in zip(y, rows):
            xmin = min(xmin, float(row.ci95_low_pp))
            xmax = max(xmax, float(row.ci95_high_pp))
            hollow = condition in placebos
            ax.plot([row.ci95_low_pp, row.ci95_high_pp], [yi, yi], color=ERRBAR, lw=0.9, zorder=2)
            ax.scatter(row.mean_te_pp, yi, s=30, marker="o", edgecolor=FOCAL,
                       facecolor="white" if hollow else FOCAL, linewidth=0.9, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([label for _, label, _ in rows], fontsize=7.4)
        ax.set_title(title, loc="left", fontsize=9.0)
        if j == 1:
            ax.set_xlabel("Frontier − No AI survival (percentage points)")
        clean(ax); panel(ax, chr(ord("a") + j))
    axes[0].set_xlim(math.floor(xmin - 2.0), math.ceil(xmax + 2.5))
    save_figure(
        fig,
        "fig3_robustness_boundaries",
        claim="The frontier survival deficit persists across rival-explanation, remediation-ablation, and execution-moat tests, collapses to zero in placebos and no-crowding controls, and reverses only in the extreme stacked all-favorable boundary.",
        source=(f"{EXPANDED.name} and {ADOPTION.name} reviewer_suite_paired_treatment_effects.csv "
                f"(50 paired markets per condition, {RUN_TAG})."),
        caption=("Figure 3. Rival explanations, remediated mechanism ablations, and appropriation boundaries. Each point is the "
                 "paired Frontier-minus-No-AI five-year survival difference within one fixed-tier condition; whiskers "
                 "are 95% confidence intervals over 50 paired markets per condition. The dashed vermillion line and light band "
                 f"mark the canonical baseline ({float(baseline.mean_te_pp):+.1f} pp). Hollow markers identify capability-removal placebos."),
        alt=(f"Two forest plots on a common scale. Canonical baseline is {float(baseline.mean_te_pp):+.1f} pp; "
             f"placebos sit near zero ({float(lookup.loc['SHAM_AI_LABELS_FREE'].mean_te_pp):+.2f} and "
             f"{float(lookup.loc['NO_INFORMATION_ADVANTAGE_FREE'].mean_te_pp):+.2f} pp), no-crowding sits at "
             f"{float(lookup.loc['NO_CROWDING'].mean_te_pp):+.2f} pp, a 5x execution moat remains negative at "
             f"{float(lookup.loc['FRONTIER_EXEC_5X'].mean_te_pp):+.1f} pp, and only the extreme all-favorable cell is positive at "
             f"{float(lookup.loc['ALL_FAVORABLE_TO_FRONTIER'].mean_te_pp):+.2f} pp."),
        uncertainty="Paired 95% normal intervals over 50 markets per condition.",
        styles={"focal": TSTY["premium"]},
    )


ADOPT_CONDITIONS = [
    "ADOPT_BASELINE", "ADOPT_FREE_AI", "ADOPT_ERROR_FREE", "ADOPT_NO_CROWDING",
    "ADOPT_COST_2X", "ADOPT_SUBSCRIPTION_ERA", "ADOPT_STRATEGIES_ALL",
    "ADOPT_FAST_LEARNING", "ADOPT_SLOW_LEARNING",
]
ADOPT_LABELS = {
    "ADOPT_BASELINE": "Baseline", "ADOPT_FREE_AI": "Free AI",
    "ADOPT_ERROR_FREE": "No hallucination/overconfidence",
    "ADOPT_NO_CROWDING": "No crowding", "ADOPT_COST_2X": "Cost 2×",
    "ADOPT_SUBSCRIPTION_ERA": "Subscription", "ADOPT_STRATEGIES_ALL": "Strategies",
    "ADOPT_FAST_LEARNING": "Fast learning", "ADOPT_SLOW_LEARNING": "Slow learning",
}
ADOPT_PLOT_LABELS = {**ADOPT_LABELS, "ADOPT_ERROR_FREE": "No halluc./overconf."}


def adoption_run_outcomes() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["condition", "run_idx", "tier", "tier_share", "survival_rate", "mean_net_worth"]
    d = pd.read_csv(ADOPTION / "reviewer_suite_per_run.csv", usecols=cols)
    d = d[d["condition"].isin(ADOPT_CONDITIONS)].copy()
    checks = d.groupby(["condition", "run_idx"])["tier_share"].sum()
    if not np.allclose(checks, 1.0, atol=1e-10, rtol=0):
        raise AssertionError("adoption tier shares do not sum to one within market")
    d["weighted_survival"] = d["tier_share"] * d["survival_rate"]
    d["weighted_net_worth"] = d["tier_share"] * d["mean_net_worth"]
    overall = (
        d.groupby(["condition", "run_idx"], as_index=False)
        .agg(population_survival=("weighted_survival", "sum"), population_net_worth=("weighted_net_worth", "sum"))
    )
    return d, overall


def main_figure_4(adopt_runs: pd.DataFrame, overall: pd.DataFrame) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 4.5), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.52})
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.25, top=0.86, wspace=0.52)
    x = np.arange(len(ADOPT_CONDITIONS)); bottom = np.zeros(len(x))
    for tier in TIERS:
        vals = [
            adopt_runs[(adopt_runs.condition == c) & (adopt_runs.tier == tier)]["tier_share"].mean() * 100
            for c in ADOPT_CONDITIONS
        ]
        a1.bar(x, vals, bottom=bottom, width=0.72, color=TCOL[tier], label=TLAB[tier],
               edgecolor="white", linewidth=0.4)
        bottom += np.asarray(vals)
    a1.set_xticks(x); a1.set_xticklabels([ADOPT_PLOT_LABELS[c] for c in ADOPT_CONDITIONS], rotation=38, ha="right", fontsize=7.1)
    a1.set_ylim(0, 108); a1.set_yticks([0, 20, 40, 60, 80, 100]); a1.set_ylabel("Mean final tier share (%)")
    a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.0,
              frameon=False, handlelength=1.0, columnspacing=0.9)
    clean(a1); panel(a1, "a")

    estimates = [
        (c, *sample_ci(overall[overall.condition == c]["population_survival"], scale=100))
        for c in ADOPT_CONDITIONS
    ]
    y = np.arange(len(estimates))[::-1]
    lo_min = min(e[2] for e in estimates)
    hi_max = max(e[3] for e in estimates)
    for yi, (_, mean, lo, hi) in zip(y, estimates):
        a2.plot([lo, hi], [yi, yi], color=ERRBAR, lw=0.9)
        a2.scatter(mean, yi, color=FOCAL, marker="D", s=28, edgecolor="white", linewidth=0.6, zorder=3)
    a2.set_yticks(y); a2.set_yticklabels([ADOPT_PLOT_LABELS[c] for c, *_ in estimates], fontsize=7.4)
    a2.set_xlabel("Population five-year survival (%)")
    a2.set_xlim(max(0, math.floor(lo_min - 5)), min(100, math.ceil(hi_max + 5)))
    clean(a2); panel(a2, "b"); a2.set_title("Population outcome at month 60", loc="left", fontsize=9.0)
    save_figure(
        fig,
        "fig4_adoption_equilibrium",
        claim="When founders can revise tier choice, month-60 composition concentrates in Basic and Advanced AI while population outcomes remain sensitive to crowding and cost conditions.",
        source=f"{ADOPTION.name}/reviewer_suite_per_run.csv (50 markets per adoption condition, {RUN_TAG}).",
        caption=("Figure 4. Endogenous adoption outcomes at month 60. Panel (a) reports mean final tier shares after "
                 "founders repeatedly update tier choice. Panel (b) reports population-wide five-year survival with "
                 "95% confidence intervals across 50 markets. These are terminal descriptions after endogenous sorting."),
        alt=("Nine stacked bars showing month-60 tier composition alongside a dot plot of population five-year survival "
             f"ranging from {min(e[1] for e in estimates):.1f}% to {max(e[1] for e in estimates):.1f}% across adoption regimes."),
        uncertainty="Panel-a shares are month-60 market means; panel-b whiskers are 95% normal intervals across 50 markets.",
        styles=TSTY,
    )


STRAT_LADDER_ROWS = [
    ("REAL_NF_C0", "Reactive lock-in (C0)"),
    ("REAL_NF_C1", "Reactive + focal-I/K pivot (C1)"),
    ("REAL_NF_DCAW1", "Current I/K aversion only (DCAW1)"),
    ("REAL_NF_C8", "Symmetric depth-2 + pivot (C8)"),
    ("REAL_NF_C8F", "Symmetric full participation (C8F)"),
    ("REAL_NF_C8FH", "Primary symmetric Poisson CH (C8FH)"),
    ("REAL_SB_C8FH", "Sequential base Poisson CH (SB C8FH)"),
    ("REAL_NF_C8FH_U05", "AI depth uplift +1 step (U05)"),
    ("REAL_NF_C8FH_U10", "AI depth uplift +2 steps (U10)"),
    ("REAL_NF_C8FH_U15", "AI depth uplift +3 steps (U15)"),
    ("REAL_NF_C8FH_FREE", "Symmetric Poisson CH, free AI"),
    ("REAL_NF_C8_FREE", "Symmetric depth-2, free AI"),
    ("REAL_NF_DIAG_C5_AI_ONLY", "Diagnostic: AI-only strategic (C5)"),
    ("REAL_NF_DIAG_C3_FRONTIER_ONLY", "Diagnostic: Frontier monopoly (C3)"),
]


def main_figure_5(strat_sum: pd.DataFrame) -> None:
    """Round 3 strategic-anticipation ladder: survival gap vs invariant value-capture tax."""
    lookup = strat_sum.set_index("condition")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 5.6), sharey=True, gridspec_kw={"wspace": 0.22})
    fig.subplots_adjust(left=0.35, right=0.975, bottom=0.11, top=0.92, wspace=0.22)
    y = np.arange(len(STRAT_LADDER_ROWS))[::-1]
    diag_keys = {"REAL_NF_DIAG_C5_AI_ONLY", "REAL_NF_DIAG_C3_FRONTIER_ONLY"}
    primary_keys = {"REAL_NF_C8FH", "REAL_SB_C8FH"}

    a1.axvline(0, color=REF, lw=0.85, ls=(0, (2, 2)), zorder=1)
    a2.axvline(0, color=REF, lw=0.85, ls=(0, (2, 2)), zorder=1)
    for yi, (cond, _) in zip(y, STRAT_LADDER_ROWS):
        r = lookup.loc[cond]
        is_diag = cond in diag_keys
        is_primary = cond in primary_keys
        col = "#7F7F7F" if is_diag else (EMPH if is_primary else FOCAL)
        mk = "s" if is_diag else ("D" if is_primary else "o")
        a1.plot([r.surv_pn_lo, r.surv_pn_hi], [yi, yi], color=ERRBAR, lw=0.9, zorder=2)
        a1.scatter(r.surv_pn, yi, s=36 if is_primary else 28, marker=mk,
                   facecolor="white" if is_diag else col, edgecolor=col, lw=1.0, zorder=3)
        a2.plot([r.vc_pn_lo, r.vc_pn_hi], [yi, yi], color=ERRBAR, lw=0.9, zorder=2)
        a2.scatter(r.vc_pn, yi, s=36 if is_primary else 28, marker=mk,
                   facecolor="white" if is_diag else col, edgecolor=col, lw=1.0, zorder=3)

    a1.set_ylim(-0.8, len(STRAT_LADDER_ROWS) + 0.55)
    a1.set_yticks(y)
    a1.set_yticklabels([lbl for _, lbl in STRAT_LADDER_ROWS], fontsize=7.4)
    a1.set_xlabel("Frontier − No AI survival (pp)", fontsize=8.2)
    a1.set_title("Five-year survival gap", loc="left", fontsize=8.8)
    a2.set_xlabel("Frontier − No AI value capture", fontsize=8.2)
    a2.set_title("Veridical convergence tax", loc="left", fontsize=8.8)
    clean(a1); panel(a1, "a")
    clean(a2); panel(a2, "b")

    c8fh = lookup.loc["REAL_NF_C8FH"]
    c3 = lookup.loc["REAL_NF_DIAG_C3_FRONTIER_ONLY"]
    save_figure(
        fig,
        "fig5_strategic_anticipation_ladder",
        claim="Under symmetric strategic anticipation, Frontier AI continues to suffer a large, invariant value-capture tax and negative survival in the primary Poisson cognitive-hierarchy benchmark; only a frontier-only cognitive monopoly turns value capture positive.",
        source=f"{ANALYSIS.name}/strategic_anticipation/strategic_anticipation_summary.csv (50 paired markets per cell, {RUN_TAG}).",
        caption=("Figure 5. Strategic-anticipation tool-symmetry ladder at realistic tier-neutral burn (OPS = 1.5725, "
                 "50 paired markets per cell). Panel (a) shows paired Frontier-minus-No-AI five-year survival differences "
                 "with 95% Student-t intervals; Panel (b) shows the paired value-capture gap (realized / latent return). "
                 "Diamonds mark the primary symmetric Poisson cognitive-hierarchy benchmarks (NF and SB); hollow squares "
                 "mark explicitly asymmetric confound diagnostics."),
        alt=(f"Two aligned forest plots across 14 strategic-anticipation cells. In the primary symmetric benchmark (C8FH), "
             f"survival gap is {c8fh.surv_pn:+.2f} pp and value capture is {c8fh.vc_pn:+.3f}. Value capture stays strongly negative "
             f"in every non-monopoly cell and turns positive ({c3.vc_pn:+.3f}, survival {c3.surv_pn:+.2f} pp) only when strategic "
             "anticipation is granted exclusively as a Frontier monopoly (C3)."),
        uncertainty="Paired 95% Student-t intervals across 50 held-out markets per condition.",
        styles={"focal": TSTY["premium"]},
    )


def main_figure_6(gps_sum: pd.DataFrame, adopt_runs: pd.DataFrame) -> None:
    """Core Suite #6 (50 paired seeds): Three-level GPS foresight diffusion,
    exogenous Frontier share crossing, staggered net-worth degradation, and
    endogenous adoption equilibrium under symmetric strategic anticipation."""
    g = gps_sum.set_index("condition")
    fig, ((a1, a2), (a3, a4)) = plt.subplots(
        2, 2, figsize=(8.2, 6.4), gridspec_kw={"wspace": 0.30, "hspace": 0.38}
    )
    fig.subplots_adjust(left=0.095, right=0.98, bottom=0.10, top=0.92, wspace=0.30, hspace=0.38)

    # Panel (a): Strategic-foresight diffusion ladder (25% -> 100% tiers strategic)
    diff_order = [
        ("DIFF_25_FRONTIER_ONLY_CROSS", "25%\nFrontier\nonly"),
        ("DIFF_50_FRONTIER_ADV", "50%\nFrontier+\nAdv"),
        ("DIFF_75_ALL_AI", "75%\nAll AI\ntiers"),
        ("DIFF_100_ALL_TIERS", "100%\nAll 4\ntiers"),
    ]
    xd = np.arange(len(diff_order))
    surv_d = [float(g.loc[c, "surv_pn_pp"]) for c, _ in diff_order]
    lo_d = [float(g.loc[c, "surv_pn_lo_pp"]) for c, _ in diff_order]
    hi_d = [float(g.loc[c, "surv_pn_hi_pp"]) for c, _ in diff_order]
    vc_d = [float(g.loc[c, "vc_pn"]) for c, _ in diff_order]

    a1.axhline(0, color=REF, lw=0.85, ls=(0, (2, 2)), zorder=1)
    a1.plot(xd, surv_d, color=FOCAL, lw=1.4, zorder=2)
    for xi, (val, lo, hi, vcv) in enumerate(zip(surv_d, lo_d, hi_d, vc_d)):
        a1.plot([xi, xi], [lo, hi], color=ERRBAR, lw=1.0, zorder=2)
        col = EMPH if val < 0 else FOCAL
        a1.scatter(xi, val, s=36, marker="D" if xi in (0, 3) else "o", color=col, edgecolor="white", lw=0.6, zorder=3)
        y_pos = hi + 1.15 if val >= 0 else lo - 1.35
        a1.text(xi, y_pos, f"VC {vcv:+.3f}", ha="center", va="center", fontsize=6.6, color="#2C3E50" if vcv >= 0 else EMPH)
    a1.set_xlim(-0.38, 3.38)
    a1.set_xticks(xd)
    a1.set_xticklabels([lbl for _, lbl in diff_order], fontsize=7.0)
    a1.set_ylim(-6.5, 21.5)
    a1.set_ylabel("Frontier − No AI survival (pp)", fontsize=8.0)
    a1.set_title("Foresight diffusion ladder (25% to 100%)", loc="left", fontsize=8.5)
    clean(a1); panel(a1, "a")

    # Panel (b): Exogenous Frontier share crossing (5-year survival, strategic vs reactive)
    shares = [2, 5, 10, 15, 20, 25, 50]
    s_conds = [f"SHARE_STRAT_F{p:02d}" for p in shares]
    r_conds = [f"SHARE_REACT_F{p:02d}" for p in shares]
    xs = np.array(shares, dtype=float)

    a2.axhline(0, color=REF, lw=0.85, ls=(0, (2, 2)), zorder=1)
    a2.axvspan(10, 15, color="#F3EFE6", alpha=0.85, zorder=0)
    endog_real = float(g.loc["ADOPT_STRAT_REAL_C8FH", "share_prem_pct"])
    a2.axvline(endog_real, color=TCOL["advanced"], lw=0.95, ls="--", zorder=1)

    ss_m = [float(g.loc[c, "surv_pn_pp"]) for c in s_conds]
    ss_lo = [float(g.loc[c, "surv_pn_lo_pp"]) for c in s_conds]
    ss_hi = [float(g.loc[c, "surv_pn_hi_pp"]) for c in s_conds]
    sr_m = [float(g.loc[c, "surv_pn_pp"]) for c in r_conds]
    sr_lo = [float(g.loc[c, "surv_pn_lo_pp"]) for c in r_conds]
    sr_hi = [float(g.loc[c, "surv_pn_hi_pp"]) for c in r_conds]

    a2.plot(xs, ss_m, color=FOCAL, lw=1.45, label="Symmetric strategic (C8FH)", zorder=3)
    for xv, mv, lo, hi in zip(xs, ss_m, ss_lo, ss_hi):
        a2.plot([xv, xv], [lo, hi], color=FOCAL, lw=0.9, alpha=0.8, zorder=2)
    a2.scatter(xs, ss_m, s=30, marker="D", color=FOCAL, edgecolor="white", lw=0.5, zorder=4)

    a2.plot(xs, sr_m, color="#6B7280", lw=1.25, ls="--", label="Reactive baseline", zorder=2)
    for xv, mv, lo, hi in zip(xs, sr_m, sr_lo, sr_hi):
        a2.plot([xv, xv], [lo, hi], color="#6B7280", lw=0.85, alpha=0.7, zorder=2)
    a2.scatter(xs, sr_m, s=26, marker="s", facecolor="white", edgecolor="#6B7280", lw=0.9, zorder=3)

    a2.text(endog_real + 1.4, 9.6, f"Endog. eq. ({endog_real:.1f}%)", fontsize=6.5, color=TCOL["advanced"], va="center")
    a2.set_xlim(-1.0, 53)
    a2.set_xticks(shares)
    a2.set_xticklabels([f"{p}%" for p in shares], fontsize=6.8)
    a2.set_ylim(-23.0, 14.5)
    a2.set_xlabel("Frontier AI market share (%)", fontsize=8.0)
    a2.set_ylabel("Frontier − No AI survival (pp)", fontsize=8.0)
    a2.set_title("Adoption-share threshold: survival", loc="left", fontsize=8.5)
    a2.legend(loc="lower left", fontsize=6.6, frameon=False)
    clean(a2); panel(a2, "b")

    # Panel (c): Staggered net-worth degradation across Frontier market shares
    a3.axhline(0, color=REF, lw=0.85, ls=(0, (2, 2)), zorder=1)
    a3.axvspan(10, 15, color="#F3EFE6", alpha=0.85, zorder=0)

    ns_m = [float(g.loc[c, "nw_pn_k"]) for c in s_conds]
    ns_lo = [float(g.loc[c, "nw_pn_lo_k"]) for c in s_conds]
    ns_hi = [float(g.loc[c, "nw_pn_hi_k"]) for c in s_conds]
    nr_m = [float(g.loc[c, "nw_pn_k"]) for c in r_conds]
    nr_lo = [float(g.loc[c, "nw_pn_lo_k"]) for c in r_conds]
    nr_hi = [float(g.loc[c, "nw_pn_hi_k"]) for c in r_conds]

    a3.plot(xs, ns_m, color=FOCAL, lw=1.45, label="Symmetric strategic (C8FH)", zorder=3)
    for xv, mv, lo, hi in zip(xs, ns_m, ns_lo, ns_hi):
        a3.plot([xv, xv], [lo, hi], color=FOCAL, lw=0.9, alpha=0.8, zorder=2)
    a3.scatter(xs, ns_m, s=30, marker="D", color=FOCAL, edgecolor="white", lw=0.5, zorder=4)

    a3.plot(xs, nr_m, color="#6B7280", lw=1.25, ls="--", label="Reactive baseline", zorder=2)
    for xv, mv, lo, hi in zip(xs, nr_m, nr_lo, nr_hi):
        a3.plot([xv, xv], [lo, hi], color="#6B7280", lw=0.85, alpha=0.7, zorder=2)
    a3.scatter(xs, nr_m, s=26, marker="s", facecolor="white", edgecolor="#6B7280", lw=0.9, zorder=3)

    pb_vc_lo = float(gps_sum.loc[gps_sum["panel"] == "frontier_share_strategic", "vc_pn"].min())
    pb_vc_hi = float(gps_sum.loc[gps_sum["panel"] == "frontier_share_strategic", "vc_pn"].max())
    a3.text(
        26.5, 580,
        f"Strategic VC tax:\n{pb_vc_lo:+.3f} to {pb_vc_hi:+.3f}\n(all 7 p < 1e-19)",
        fontsize=6.5, color=EMPH, bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=EMPH, lw=0.6),
    )
    a3.set_xlim(-1.0, 53)
    a3.set_xticks(shares)
    a3.set_xticklabels([f"{p}%" for p in shares], fontsize=6.8)
    a3.set_ylim(-1200, 1420)
    a3.set_xlabel("Frontier AI market share (%)", fontsize=8.0)
    a3.set_ylabel("Frontier − No AI net worth ($k)", fontsize=8.0)
    a3.set_title("Staggered crossing: net worth vs. VC", loc="left", fontsize=8.5)
    a3.legend(loc="lower left", fontsize=6.6, frameon=False)
    clean(a3); panel(a3, "c")

    # Panel (d): Endogenous Month-60 Frontier share (Reactive vs Symmetric Strategic)
    react_base = sample_ci(adopt_runs[(adopt_runs.condition == "ADOPT_BASELINE") & (adopt_runs.tier == "premium")]["tier_share"], scale=100)
    react_free = sample_ci(adopt_runs[(adopt_runs.condition == "ADOPT_FREE_AI") & (adopt_runs.tier == "premium")]["tier_share"], scale=100)
    endog_items = [
        ("Reactive: priced\n(ADOPT_BASELINE)", react_base[0], react_base[1], react_base[2], "#6B7280"),
        ("Reactive: free AI\n(ADOPT_FREE_AI)", react_free[0], react_free[1], react_free[2], "#9CA3AF"),
        ("Strategic: priced\n(BASE_NF_C8FH)", float(g.loc["ADOPT_STRAT_BASE_C8FH", "share_prem_pct"]), float(g.loc["ADOPT_STRAT_BASE_C8FH", "share_prem_lo_pct"]), float(g.loc["ADOPT_STRAT_BASE_C8FH", "share_prem_hi_pct"]), FOCAL),
        ("Strategic: free AI\n(BASE_NF_C8FH)", float(g.loc["ADOPT_STRAT_BASE_C8FH_FREE", "share_prem_pct"]), float(g.loc["ADOPT_STRAT_BASE_C8FH_FREE", "share_prem_lo_pct"]), float(g.loc["ADOPT_STRAT_BASE_C8FH_FREE", "share_prem_hi_pct"]), TCOL["advanced"]),
        ("Strategic: priced\n(REAL_NF_C8FH)", float(g.loc["ADOPT_STRAT_REAL_C8FH", "share_prem_pct"]), float(g.loc["ADOPT_STRAT_REAL_C8FH", "share_prem_lo_pct"]), float(g.loc["ADOPT_STRAT_REAL_C8FH", "share_prem_hi_pct"]), FOCAL),
        ("Strategic: free AI\n(REAL_NF_C8FH)", float(g.loc["ADOPT_STRAT_REAL_C8FH_FREE", "share_prem_pct"]), float(g.loc["ADOPT_STRAT_REAL_C8FH_FREE", "share_prem_lo_pct"]), float(g.loc["ADOPT_STRAT_REAL_C8FH_FREE", "share_prem_hi_pct"]), TCOL["advanced"]),
    ]
    ye = np.arange(len(endog_items))[::-1]
    a4.axvspan(10, 15, color="#F3EFE6", alpha=0.85, zorder=0)
    a4.axvline(20, color=EMPH, lw=0.9, ls=":", zorder=1)
    for yi, (_, m, lo, hi, col) in zip(ye, endog_items):
        a4.barh(yi, m, height=0.58, color=col, alpha=0.85, edgecolor="white", lw=0.4, zorder=2)
        a4.plot([lo, hi], [yi, yi], color=ERRBAR, lw=1.0, zorder=3)
        a4.text(hi + 0.45, yi, f"{m:.1f}%", va="center", ha="left", fontsize=6.9, color="#2C3E50")
    a4.text(12.5, 5.98, "10–15%\ncrossing", ha="center", va="top", fontsize=6.2, color="#555E6B")
    a4.text(20.4, 0.0, "20% sig.\nsurv loss", ha="left", va="bottom", fontsize=6.2, color=EMPH)
    a4.set_yticks(ye)
    a4.set_yticklabels([lbl for lbl, *_ in endog_items], fontsize=6.6)
    a4.set_ylim(-0.65, 6.45)
    a4.set_xlim(0, 25.0)
    a4.set_xlabel("Month-60 endogenous Frontier share (%)", fontsize=8.0)
    a4.set_title("Endogenous equilibrium stays scarce", loc="left", fontsize=8.5)
    clean(a4); panel(a4, "d")

    f02_s = float(g.loc["SHARE_STRAT_F02", "surv_pn_pp"])
    f20_s = float(g.loc["SHARE_STRAT_F20", "surv_pn_pp"])
    f50_s = float(g.loc["SHARE_STRAT_F50", "surv_pn_pp"])
    save_figure(
        fig,
        "fig6_third_order_gps_thresholds",
        claim="Unilateral strategic advantage erodes as foresight diffuses across tiers; under symmetric strategic anticipation, Frontier survival degrades monotonically with market share (turning significantly negative by 20% and net worth by 50%), while endogenous adoption self-limits Frontier share to 2.2–7.2% even when AI is free.",
        source=f"{THIRD_ORDER_GPS.name}/third_order_gps_summary.csv & {ADOPTION.name}/reviewer_suite_per_run.csv (50 paired markets per cell, {RUN_TAG}).",
        caption=("Figure 6. Three-level GPS strategic diffusion, exogenous Frontier adoption-share thresholds, and endogenous "
                 "strategic adoption equilibria (50 paired markets per condition, N = 1,000, 60 rounds, commit 82ac982). "
                 "Panel (a) traces comparative-static foresight diffusion from 25% (Frontier-only) to 100% (all four tiers). "
                 "Panels (b) and (c) sweep Frontier population share from 2% to 50% under symmetric strategic anticipation "
                 "(REAL_NF_C8FH) versus reactive scoring (BASELINE), showing staggered degradation across value capture "
                 "(negative at all shares), five-year survival (positive at 2–5%, crossing zero in 10–15%, significantly negative "
                 "by 20%), and net worth (significantly negative by 50%). Panel (d) compares month-60 endogenous Frontier adoption "
                 "shares across reactive and symmetric strategic regimes with realistic marginal pricing and zero AI fees."),
        alt=(f"Four-panel 50-seed summary figure. Panel (a): survival drops from +13.74 pp at 25% strategic to -1.59 pp at 100%. "
             f"Panel (b): strategic survival declines monotonically from {f02_s:+.2f} pp at 2% to {f20_s:+.2f} pp at 20% and {f50_s:+.2f} pp at 50%. "
             f"Panel (c): strategic net worth declines from +$633k at 2% to -$451k at 50% while VC stays between {pb_vc_lo:+.3f} and {pb_vc_hi:+.3f}. "
             "Panel (d): endogenous Frontier share remains 2.2–3.6% priced and 6.6–7.2% free under symmetric strategic anticipation."),
        uncertainty="95% Student-t intervals across 50 paired held-out markets per condition.",
        styles={"focal": TSTY["premium"]},
    )


def appendix_figure_a1(ledger_run: pd.DataFrame) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"wspace": 0.50})
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.22, top=0.77, wspace=0.50)
    x = np.arange(4)
    created = ledger_run.groupby("tier")["created_share"].mean().reindex(TIERS) * 100
    self_created = ledger_run.groupby("tier")["self_created_share"].mean().reindex(TIERS) * 100
    other = created - self_created
    public = 100 - created
    bottom = np.zeros(4)
    stack = [("Public / pre-existing", public, "#BFBFBF"),
             ("Created by focal founder", self_created, TCOL["advanced"]),
             ("Created by another founder", other, EMPH)]
    handles = []
    for label, values, color in stack:
        bars = a1.bar(x, values.to_numpy(), bottom=bottom, width=0.64, color=color, label=label,
                      edgecolor="white", linewidth=0.4)
        handles.append(bars[0])
        bottom += values.to_numpy()
    a1.set_xticks(x); a1.set_xticklabels([TLAB[t] for t in TIERS], rotation=25, ha="right")
    a1.set_ylim(0, 110); a1.set_yticks([0, 20, 40, 60, 80, 100]); a1.set_ylabel("Share of matured investments (%)")
    fig.legend(handles, [label for label, _, _ in stack], loc="upper center", bbox_to_anchor=(0.5, 0.99),
               fontsize=7.2, ncol=3, frameon=False, handlelength=1.2, columnspacing=1.2)
    clean(a1); panel(a1, "a")

    top5_means: dict[str, float] = {}
    for i, tier in enumerate(TIERS):
        mean, lo, hi = sample_ci(ledger_run[ledger_run.tier == tier]["top5_share"], scale=100)
        top5_means[tier] = mean
        st = TSTY[tier]
        a2.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], fmt=st["marker"], ms=st["markersize"],
                    color=st["color"], mfc=st["color"], mec="white", mew=0.7,
                    ecolor=ERRBAR, elinewidth=0.8, capsize=2.5)
        a2.annotate(f"{mean:.1f}", (i, hi), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=7.2, color=st["color"])
    y0, y1 = a2.get_ylim()
    a2.set_ylim(y0, y1 + 0.14 * (y1 - y0))
    a2.set_xticks(x); a2.set_xticklabels([TLAB[t] for t in TIERS], rotation=25, ha="right")
    a2.set_ylabel("Top-five fingerprint share (%)")
    clean(a2); panel(a2, "b")
    lower_min = min(top5_means[t] for t in ["none", "basic", "advanced"])
    lower_max = max(top5_means[t] for t in ["none", "basic", "advanced"])
    save_figure(
        fig,
        "figA1_created_concentration",
        claim="Frontier founders primarily enter niches created by others, yet their realized investments concentrate on a much smaller set of opportunity fingerprints.",
        source=f"{EXPANDED.name}: 50 BASELINE venture ledgers ({RUN_TAG}).",
        caption=("Appendix Figure A1. Created opportunities and realized investment concentration. Panel (a) decomposes "
                 "matured investments by opportunity origin. Panel (b) reports the within-market share of each tier's "
                 "investments placed on its five most-used opportunity fingerprints; whiskers are 95% confidence intervals "
                 "over 50 paired markets."),
        alt=(f"Frontier places {top5_means['premium']:.1f} percent of matured investments on its five most-used "
             f"opportunity fingerprints, versus {lower_min:.1f} to {lower_max:.1f} percent for lower tiers."),
        uncertainty="Panel-a market means; panel-b 95% normal intervals across 50 markets.",
        styles=TSTY,
    )


def appendix_figure_a2(capacity: pd.DataFrame) -> None:
    grid = capacity[
        capacity["lambda"].isin([1.0, 1.5, 2.0])
        & capacity["gamma"].isin([1.0, 1.5, 2.0])
        & capacity["kappa"].isin([1.0, 1.5, 2.0])
        & np.isclose(capacity["capacity_scale"], 1.0)
        & np.isclose(capacity["capacity_sigma"], 1.5)
        & np.isclose(capacity["action_hhi_blend"], 0.0)
        & np.isclose(capacity["decision_crowding_aversion"], 0.0)
    ].copy()
    if len(grid) != 27:
        raise AssertionError(f"capacity structural grid should have 27 cells, found {len(grid)}")
    vmin, vmax = float(grid.frontier_effect_pp.min()), float(grid.frontier_effect_pp.max())
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.35), gridspec_kw={"wspace": 0.34})
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.36, top=0.86, wspace=0.34)
    image = None
    for ax, kappa in zip(axes, [1.0, 1.5, 2.0]):
        d = grid[np.isclose(grid.kappa, kappa)].pivot(index="gamma", columns="lambda", values="frontier_effect_pp")
        d = d.reindex(index=[2.0, 1.5, 1.0], columns=[1.0, 1.5, 2.0])
        image = ax.imshow(d.to_numpy(), cmap="cividis", vmin=vmin, vmax=vmax, aspect="equal")
        for i in range(3):
            for j in range(3):
                value = float(d.iloc[i, j])
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=7.2,
                        color=tv.contrast_text_color(matplotlib.colors.to_hex(image.cmap(image.norm(value)))))
        ax.set_xticks(range(3)); ax.set_xticklabels(["1.0", "1.5", "2.0"])
        ax.set_yticks(range(3)); ax.set_yticklabels(["2.0", "1.5", "1.0"])
        ax.set_xlabel("Penalty strength, λ")
        if ax is axes[0]:
            ax.set_ylabel("Convexity, γ")
        ax.set_title(f"Oversubscription threshold, κ = {kappa:.1f}", fontsize=8.2)
        for spine in ax.spines.values():
            spine.set_visible(False)
    assert image is not None
    cax = fig.add_axes([0.17, 0.13, 0.74, 0.055])
    cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
    cbar.set_label("Frontier − No AI survival (percentage points; darker = larger deficit)", fontsize=8)
    save_figure(
        fig,
        "figA2_capacity_grid",
        claim="The frontier survival deficit remains negative throughout the pre-specified 27-cell structural capacity grid.",
        source=f"{CAPACITY.name}/capacity_identification_summary.csv (50 paired markets per cell, {RUN_TAG}).",
        caption=("Appendix Figure A2. Structural capacity-identification grid. Each cell is the paired Frontier-minus-No-AI "
                 "five-year survival difference for one combination of penalty strength (lambda), convexity (gamma), "
                 "and the oversubscription threshold (kappa) over 50 paired markets."),
        alt=(f"Three annotated three-by-three heatmaps for oversubscription thresholds 1.0, 1.5, and 2.0. All 27 cells are negative, "
             f"ranging from {vmin:.1f} to {vmax:.1f} percentage points."),
        uncertainty="Point estimates over 50 paired markets per grid cell; full standard errors are in Appendix Table A2.",
        styles=None,
    )


def appendix_figure_a3(perf: pd.DataFrame, posthoc: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(7.5, 6.3))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.18])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
    fig.subplots_adjust(left=0.34, right=0.985, bottom=0.09, top=0.95, hspace=0.62, wspace=0.50)
    for ax, mode, letter in zip(axes[:2], ["common", "appropriable"], ["a", "b"]):
        dmode = perf[(perf["outcome"] == "five_year_survival") & (perf["mode"] == mode)]
        for tier in ["none", "premium"]:
            d = dmode[dmode["tier"] == tier].sort_values("elasticity")
            st = TSTY[tier]
            x = d["elasticity"].to_numpy(); y = d["mean_delta_vs_baseline"].to_numpy()
            lo = d["ci95_low"].to_numpy(); hi = d["ci95_high"].to_numpy()
            ax.plot(x, y, color=st["color"], linestyle=st["linestyle"], lw=st["linewidth"], label=TLAB[tier])
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=st["marker"], ms=st["markersize"],
                        color=st["color"], mfc=st["color"], mec="white", mew=0.7,
                        ecolor=ERRBAR, elinewidth=0.8, capsize=2.3)
        ax.axhline(0, color=REF, lw=0.8, ls=(0, (2, 2)))
        ax.set_xticks([0.25, 0.5, 1.0]); ax.set_xlabel("Demand elasticity, ψ")
        if ax is axes[0]:
            ax.set_ylabel("Survival change vs baseline (pp)")
            ax.legend(loc="lower right", fontsize=7.2, frameon=False)
        ax.set_title("Common performed demand" if mode == "common" else "Appropriable performed demand",
                     loc="left", fontsize=8.4)
        clean(ax); panel(ax, letter)

    ax = axes[2]
    d = posthoc[posthoc["condition"] != "SEQUENTIAL_SIGNAL_BASELINE"].copy()
    labels = {
        "WEAK_TARGETING_LOW": "Weak targeting, low", "WEAK_TARGETING_HIGH": "Weak targeting, high",
        "STRONG_TARGETING_PLACEBO": "Strong-target placebo", "WEAK_AGENT_TARGETING_ENDOGENOUS": "Endogenous weak-agent target",
        "MANIPULATION_AMPLIFY": "Signal amplification", "MANIPULATION_DECOY": "Decoy signal",
        "WEAK_TARGETING_PLUS_DECOY": "Targeting + decoy",
    }
    d = d.sort_values("survival_delta_pp")
    y = np.arange(len(d))
    ax.axvline(0, color=REF, lw=0.8, ls=(0, (2, 2)))
    for yi, row in enumerate(d.itertuples()):
        ax.plot([row.survival_delta_ci95_low_pp, row.survival_delta_ci95_high_pp], [yi, yi], color=ERRBAR, lw=0.9)
        hollow = row.survival_delta_ci95_low_pp <= 0 <= row.survival_delta_ci95_high_pp
        ax.scatter(row.survival_delta_pp, yi, s=30, marker="o", edgecolor=FOCAL,
                   facecolor="white" if hollow else FOCAL, linewidth=0.9, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([labels[c] for c in d.condition], fontsize=6.9)
    ax.set_xlabel("Survival change vs matched control (pp)")
    ax.set_title("Exploratory strategic probes", loc="left", fontsize=8.4)
    clean(ax); panel(ax, "c")
    save_figure(
        fig,
        "figA3_performativity_strategic",
        claim="Common performed demand raises absolute survival without eliminating the relative frontier gap; appropriable performed demand is near zero, while strategic targeting further lowers frontier survival.",
        source=(f"{ANALYSIS.name}/performativity/performative_vs_baseline_paired_deltas.csv and "
                f"strategic_posthoc/posthoc_frontier_paired_effects.csv (50 paired markets per condition, {RUN_TAG})."),
        caption=("Appendix Figure A3. Performativity and exploratory strategic counterfactuals. Panels (a) and (b) show "
                 "No-AI and Frontier survival changes from their canonical baselines as performed-demand elasticity increases. "
                 "Panel (c) shows frontier survival changes relative to each strategic condition's declared matched control. "
                 "Hollow markers denote estimates whose 95% interval includes zero."),
        alt=("Three-panel figure showing common performed demand lifting both tiers, appropriable demand near zero, "
             "and exploratory targeting probes lowering Frontier survival."),
        uncertainty="Paired 95% normal intervals over 50 markets per condition.",
        styles={"No AI": TSTY["none"], "Frontier": TSTY["premium"]},
    )


def appendix_figure_a4(strat_per_run: pd.DataFrame) -> None:
    """Four-tier profiles and mechanism decomposition under symmetric strategic anticipation (50 seeds)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.6), gridspec_kw={"wspace": 0.42})
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.23, top=0.80, wspace=0.42)
    regimes = [
        ("REAL_NF_C0", "Reactive (C0)", "#7F7F7F", "--", "o"),
        ("REAL_NF_DCAW1", "Current I/K (DCAW1)", TCOL["basic"], "-.", "^"),
        ("REAL_NF_C8FH", "Symmetric CH (C8FH)", EMPH, "-", "D"),
        ("REAL_NF_DIAG_C3_FRONTIER_ONLY", "Monopoly (C3 diag.)", TCOL["advanced"], ":", "s"),
    ]
    x = np.arange(4)
    panels = [
        ("surv", 100.0, "Five-year survival (%)", "Survival across tiers"),
        ("val_cap", 1.0, "Value capture (realized / latent)", "Value capture across tiers"),
        ("sat_mat", 1.0, "Maturity capacity load (I/K)", "Endogenous crowding load"),
    ]
    for j, (col, scale, ylabel, title) in enumerate(panels):
        ax = axes[j]
        for cond, lbl, color, ls, mk in regimes:
            sub = strat_per_run[strat_per_run["condition"] == cond]
            means, errs = [], []
            for t in TIERS:
                m, lo, hi = sample_ci(sub[sub["tier"] == t][col], scale=scale)
                means.append(m)
                errs.append(hi - m)
            ax.plot(x, means, color=color, ls=ls, lw=1.3, label=lbl)
            ax.errorbar(x, means, yerr=errs, fmt=mk, ms=4.5, color=color, mfc=color, mec="white", mew=0.6,
                        ecolor=ERRBAR, elinewidth=0.7, capsize=2.0)
        ax.set_xticks(x); ax.set_xticklabels([TLAB[t] for t in TIERS], rotation=25, ha="right", fontsize=7.2)
        ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=8.4)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.16 * (y1 - y0))
        clean(ax); panel(ax, chr(ord("a") + j))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=4, fontsize=7.0, frameon=False, handlelength=1.6, columnspacing=1.0)
    save_figure(
        fig,
        "figA4_strategic_mechanism_profiles",
        claim="Symmetric strategic anticipation lifts survival for all tiers but leaves Frontier founders facing the highest maturity crowding load and lowest value capture across tiers; only an asymmetric Frontier monopoly reverses the pattern.",
        source=f"{STRATEGIC.name}/strategic_anticipation_per_run.csv (50 paired markets, {RUN_TAG}).",
        caption=("Appendix Figure A4. Four-tier mechanism profiles under realistic burn (OPS = 1.5725, 50 paired markets). "
                 "Panels compare Reactive lock-in (C0), observable current-I/K aversion (DCAW1), primary symmetric Poisson "
                 "cognitive hierarchy (C8FH), and the asymmetric Frontier-monopoly diagnostic (C3) across (a) five-year survival, "
                 "(b) value capture, and (c) maturity capacity saturation (I/K)."),
        alt=("Three tier-profile line charts comparing C0, DCAW1, C8FH, and C3 across all four tiers for survival, "
             "value capture, and maturity capacity load."),
        uncertainty="95% normal intervals across 50 paired markets per tier and condition.",
        styles=None,
    )


def write_table(
    path: Path,
    title: str,
    header: Sequence[str],
    rows: Iterable[Sequence[str]],
    note: str,
    align: Sequence[str] | None = None,
) -> None:
    align = list(align or (["left"] + ["right"] * (len(header) - 1)))
    tokens = {"left": "---", "right": "---:", "center": ":---:"}
    if len(align) != len(header) or any(value not in tokens for value in align):
        raise ValueError("align must contain one of left/right/center for every table column")
    lines = [f"**{title}**", "", "| " + " | ".join(header) + " |", "|" + "|".join(tokens[value] for value in align) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    lines.extend(["", f"*Note.* {note}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_table_1(summary: pd.DataFrame, fixed_run: pd.DataFrame, ledger_run: pd.DataFrame) -> None:
    panel_a: list[list[str]] = []
    for tier in TIERS:
        ld = ledger_run[ledger_run.tier == tier]
        sight = sample_ci(ld.sight_pct, scale=100)
        realized = sample_ci(ld.realized_return)
        s = summary[(summary.condition == "BASELINE") & (summary.tier == tier)].iloc[0]
        survival = z_ci(s.survival_mean, s.survival_sd, int(s.n_runs), scale=100)
        networth = s.mean_net_worth / 1e6
        panel_a.append([
            TLAB[tier], fmt_ci(*sight, digits=1), fmt_ci(*realized, digits=3),
            f"{networth:.3f}", fmt_ci(*survival, digits=1),
        ])
    panel_b: list[list[str]] = []
    base = fixed_run[fixed_run.condition == "BASELINE"]
    mechanisms = [
        ("Matured investments", "matured_investment_count", 1.0, 1),
        ("Capacity load at maturity", "mean_capacity_saturation_at_maturity", 1.0, 2),
        ("Postcommitment rival-capacity ratio", "mean_post_commitment_rival_capacity_ratio", 1.0, 2),
        ("Crowding return multiplier", "mean_crowding_return_multiplier", 1.0, 3),
        ("Realized latent-value capture", "mean_realized_latent_capture", 1.0, 3),
    ]
    for label, col, scale, digits in mechanisms:
        noai = base[base.tier == "none"].set_index("run_idx")[col]
        frontier = base[base.tier == "premium"].set_index("run_idx")[col]
        diff = paired_ci(frontier, noai, scale=scale)
        panel_b.append([
            label, f"{noai.mean() * scale:.{digits}f}", f"{frontier.mean() * scale:.{digits}f}",
            fmt_ci(diff[0], diff[1], diff[2], digits=digits, signed=True),
        ])
    lines = [
        "**Table 1. Baseline tier gradient and proximate process diagnostics**", "", "*Panel A. Tier gradient*", "",
        "| Tier | Top-decile selection (%) | Realized return (×) | Net worth ($M) | Five-year survival (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in panel_a)
    lines.extend([
        "", "*Panel B. Proximate process diagnostics*", "",
        "| Mechanism | No AI mean | Frontier mean | Paired difference [95% CI] |",
        "|---|---:|---:|---:|",
    ])
    lines.extend("| " + " | ".join(row) + " |" for row in panel_b)
    lines.extend([
        "",
        (f"*Note.* Source: {RUN_TAG} (commit {CANONICAL_COMMIT[:7]}). Panel A reports tier means with 95% confidence "
         "intervals across 50 paired markets. Panel B reports No-AI and Frontier means with paired Frontier-minus-No-AI "
         "differences and 95% intervals."),
        "",
    ])
    (GENDIR / "table1_baseline_gradient.md").write_text("\n".join(lines), encoding="utf-8")


TABLE2_SPECS = [
    ("Innovation channel", "innovation_count", "Innovation attempts", 1.0, 2),
    ("Innovation channel", "innovation_success_count", "Successful innovations", 1.0, 2),
    ("Innovation channel", "new_combinations_created", "New knowledge combinations", 1.0, 2),
    ("Innovation channel", "niches_discovered", "Niches discovered", 1.0, 2),
    ("Innovation channel", "mean_innovation_quality", "Innovation quality†", 1.0, 3),
    ("Market channel", "invest_roic", "Investment return per dollar†", 1.0, 3),
    ("Market channel", "value_capture_mean", "Value capture†", 1.0, 3),
    ("Market channel", "net_worth", "Terminal net worth ($000)", 1e-3, 0),
    ("Market channel", "survived", "Five-year survival (pp)", 100.0, 1),
]


def build_table_2(ates: pd.DataFrame) -> None:
    rows: list[list[str]] = []
    frontier = ates[ates.tier == "premium"].set_index("outcome")
    current_family = None
    for family, outcome, label, scale, digits in TABLE2_SPECS:
        if family != current_family:
            rows.append([f"*{family}*", "", "", "", ""]); current_family = family
        row = frontier.loc[outcome]
        base = float(row.mean_none) * scale
        effect = float(row.ate_paired) * scale
        if "mean_treated" in frontier.columns and pd.notna(row.mean_treated):
            treated = float(row.mean_treated) * scale
        else:
            if int(row.n_runs) != 50:
                raise AssertionError(f"Table 2 outcome {outcome} lacks matched mean_treated with n_runs={row.n_runs}")
            treated = base + effect
        lo = effect - 1.96 * float(row.se_paired) * scale
        hi = effect + 1.96 * float(row.se_paired) * scale
        rows.append([
            label, f"{base:.{digits}f}", f"{treated:.{digits}f}",
            fmt_ci(effect, lo, hi, digits=digits, signed=True), fmt_p(float(row.p_holm_family)),
        ])
    write_table(
        GENDIR / "table2_channel_effects.md",
        "Table 2. Baseline Frontier effects by outcome channel",
        ["Outcome", "No AI mean", "Frontier mean", "Paired effect [95% CI]", "Holm-adjusted p"],
        rows,
        ("Effects compare Frontier with No AI within the same 50 markets. Holm p-values control family-wise error within "
         "the survival (6 contrasts), economic (30), and innovation (24) outcome families across all three AI tiers. "
         "†Conditional channel summaries are descriptive rather than clean average treatment effects."),
    )


TABLE3_CONDITIONS = [
    ("SHAM_AI_LABELS_FREE", "Labels-only placebo", "Tier label without capability"),
    ("NO_INFORMATION_ADVANTAGE_FREE", "No information advantage", "Human-level information; AI free"),
    ("FREE_AI", "Free AI", "All modeled AI usage charges zero"),
    ("NO_AI_ERRORS", "No hallucination/overconfidence", "Hallucination and overconfidence removed"),
    ("NO_FORECAST_MISS_LEARNING", "No forecast-miss learning", "Symmetric disconfirmation learning disabled"),
    ("NO_COMPETITION_OPCOST", "No competitive burn surcharge", "Crowding operates strictly via I/K dilution"),
    ("SCARCITY_CEILING_HARD", "Hard scarcity ceiling", "Hard return cap nested inside smooth ceiling"),
    ("HEAVY_TAIL_RETURNS_LINEAR", "Uncapped linear returns", "Linear returns nested inside smooth ceiling"),
    ("NO_CROWDING", "No crowding", "Competition and convex dilution disabled"),
    ("NO_RETURN_DILUTION", "No return dilution", "Only convex saturation term disabled"),
    ("CAPACITY_AWARE_SELECTION", "Capacity-aware selection", "Full pricing of observed current capacity load"),
    ("OPEN_ACTION_PIVOT", "Focal-I/K mid-horizon pivot", "Abandonment triggered by focal opportunity I/K"),
    ("WEALTH_SCALED_COMPUTE", "Wealth-scaled compute", "Analysis breadth grows with founder resources"),
    ("FRONTIER_STRATEGY_COMPOSITE", "Frontier strategy composite", "Consensus, comparative, complement rules"),
    ("FRONTIER_EXEC_5X", "Execution moat 5×", "Frontier execution multiplier"),
    ("FRONTIER_REASONING_NO_ERROR", "Frontier near-error-free", "Near-perfect reasoning, zero hallucination"),
    ("FRONTIER_PUBLIC_OMNISCIENCE", "Frontier near-omniscient coverage", "Maximal public coverage and reasoning"),
    ("ALL_FAVORABLE_TO_FRONTIER", "All favorable dials", "Extreme stacked reversal boundary"),
]


def build_table_3(outcomes: pd.DataFrame) -> None:
    d = outcomes[outcomes.tier == "premium"].set_index(["condition", "outcome"])
    rows = []
    for condition, label, manipulation in TABLE3_CONDITIONS:
        values = []
        for outcome, digits in [("terminal_net_worth", 0), ("knowledge_combinations", 2), ("five_year_survival", 1)]:
            row = d.loc[(condition, outcome)]
            if condition in {"NO_INFORMATION_ADVANTAGE_FREE", "SHAM_AI_LABELS_FREE", "NO_CROWDING"} and outcome == "five_year_survival":
                digits = 2
            values.append(fmt_ci(row.mean_effect, row.ci95_low, row.ci95_high, digits=digits, signed=True))
        rows.append([label, manipulation, *values])
    write_table(
        GENDIR / "table3_robustness_boundaries.md",
        "Table 3. Selected rival-explanation, remediated-ablation, and boundary tests",
        ["Condition", "Manipulation", "Δ Net worth ($000)", "Δ combinations", "Δ survival (pp)"],
        rows,
        ("Each cell is the paired Frontier-minus-No-AI mean with a 95% confidence interval over 50 markets. "
         "The all-favorable condition is an intentionally unrealistic reversal boundary."),
        align=["left", "left", "right", "right", "right"],
    )


def build_table_4(perf: pd.DataFrame, posthoc: pd.DataFrame) -> None:
    panel_a: list[list[str]] = []
    survival = perf[perf.outcome == "five_year_survival"].copy()
    survival["p_t"] = t_pvalue(survival.mean_delta_vs_baseline, survival.sd_delta, survival.n_paired_runs)
    survival["p_holm_24"] = holm_adjust(survival.p_t.to_numpy())
    paired = pd.read_csv(ANALYSIS / "performativity" / "performative_paired_outcomes.csv")
    gap = paired[(paired.tier == "premium") & (paired.outcome == "five_year_survival")].set_index("condition")
    for condition in [
        "PERFORMATIVE_COMMON_025", "PERFORMATIVE_COMMON_050", "PERFORMATIVE_COMMON_100",
        "PERFORMATIVE_APPROPRIABLE_025", "PERFORMATIVE_APPROPRIABLE_050", "PERFORMATIVE_APPROPRIABLE_100",
    ]:
        none = survival[(survival.condition == condition) & (survival.tier == "none")].iloc[0]
        frontier = survival[(survival.condition == condition) & (survival.tier == "premium")].iloc[0]
        g = gap.loc[condition]
        label = f"{frontier['mode'].title()}, ψ={frontier['elasticity']:.2f}"
        panel_a.append([
            label,
            fmt_ci(none.mean_delta_vs_baseline, none.ci95_low, none.ci95_high, 1, True),
            fmt_ci(frontier.mean_delta_vs_baseline, frontier.ci95_low, frontier.ci95_high, 1, True),
            fmt_ci(g.mean_effect, g.ci95_low, g.ci95_high, 1, True),
            fmt_p(float(frontier.p_holm_24)),
        ])
    panel_b: list[list[str]] = []
    d = posthoc[posthoc.condition != "SEQUENTIAL_SIGNAL_BASELINE"].copy()
    d["p_t"] = t_pvalue(d.survival_delta_pp, d.survival_delta_sd_pp, d.n_runs)
    d["p_holm_7"] = holm_adjust(d.p_t.to_numpy())
    labels = {
        "WEAK_TARGETING_LOW": "Weak targeting, low", "WEAK_TARGETING_HIGH": "Weak targeting, high",
        "STRONG_TARGETING_PLACEBO": "Strong-target placebo", "WEAK_AGENT_TARGETING_ENDOGENOUS": "Endogenous weak-agent targeting",
        "MANIPULATION_AMPLIFY": "Signal amplification", "MANIPULATION_DECOY": "Decoy signal",
        "WEAK_TARGETING_PLUS_DECOY": "Weak targeting + decoy",
    }
    for row in d.itertuples():
        survival_ci = fmt_ci(row.survival_delta_pp, row.survival_delta_ci95_low_pp,
                             row.survival_delta_ci95_high_pp, 1, True)
        capital_ci = fmt_ci(row.mean_final_capital_delta / 1000, row.mean_final_capital_delta_ci95_low / 1000,
                            row.mean_final_capital_delta_ci95_high / 1000, 0, True)
        panel_b.append([labels[row.condition], row.reference_condition.replace("_", " ").title(), survival_ci,
                        capital_ci, fmt_p(float(row.p_holm_7))])
    lines = [
        "**Table 4. Performed-demand and exploratory strategic analyses**", "",
        "*Panel A. Performed demand*", "",
        "| Condition | No-AI survival change | Frontier survival change | Frontier − No AI gap | Holm p for Frontier change |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in panel_a)
    lines.extend([
        "", "*Panel B. Exploratory strategic post hoc probes*", "",
        "| Condition | Matched control | Δ survival (pp) | Δ capital ($000) | Holm p |",
        "|---|---|---:|---:|---:|",
    ])
    lines.extend("| " + " | ".join(row) + " |" for row in panel_b)
    lines.extend([
        "",
        ("*Note.* Panel A changes are relative to each tier's canonical baseline (Holm-adjusted across 24 tier-by-dose "
         "contrasts). Panel B compares Frontier founders with each condition's matched control (Holm-adjusted across 7 "
         "non-control probes). All intervals use 50 paired markets."),
        "",
    ])
    (GENDIR / "table4_new_probes.md").write_text("\n".join(lines), encoding="utf-8")


def build_table_5(adopt_runs: pd.DataFrame, overall: pd.DataFrame) -> None:
    rows = []
    for condition in ADOPT_CONDITIONS:
        shares = [
            adopt_runs[(adopt_runs.condition == condition) & (adopt_runs.tier == tier)].tier_share.mean() * 100
            for tier in TIERS
        ]
        surv = sample_ci(overall[overall.condition == condition].population_survival, scale=100)
        net = sample_ci(overall[overall.condition == condition].population_net_worth, scale=1e-6)
        rows.append([ADOPT_LABELS[condition], *[f"{v:.1f}" for v in shares], fmt_ci(*surv, 1), fmt_ci(*net, 3)])
    write_table(
        GENDIR / "table5_adoption.md",
        "Table 5. Endogenous adoption outcomes at month 60",
        ["Condition", "No AI (%)", "Basic (%)", "Advanced (%)", "Frontier (%)", "Population survival (%)", "Net worth ($M)"],
        rows,
        ("Tier shares are mean final shares over 50 markets. Population outcomes weight tier-specific means by the "
         "realized share in each market; brackets are 95% confidence intervals across markets."),
    )


def build_table_6(strat_sum: pd.DataFrame) -> None:
    """Round 3 Strategic-Anticipation 33-cell production table (50 paired seeds)."""
    strat_sum.to_csv(GENDIR / "table6_strategic_anticipation.csv", index=False)
    rows = []
    for r in strat_sum.itertuples():
        rows.append([
            r.condition,
            r.family,
            f"{r.pooled_surv:.1f}",
            fmt_ci(r.surv_pn, r.surv_pn_lo, r.surv_pn_hi, 2, True),
            fmt_p(float(r.surv_pn_p)),
            f"{r.surv_pa:+.2f}",
            fmt_p(float(r.surv_pa_p)),
            fmt_ci(r.nw_pn, r.nw_pn_lo, r.nw_pn_hi, 0, True),
            fmt_ci(r.vc_pn, r.vc_pn_lo, r.vc_pn_hi, 3, True),
            fmt_p(float(r.vc_pn_p)),
        ])
    write_table(
        GENDIR / "table6_strategic_anticipation.md",
        "Table 6. Round 3 Strategic-Anticipation Tool-Symmetry Factorial (50 paired markets per cell)",
        [
            "Condition", "Family", "Pooled surv (%)",
            "P−N surv (pp) [95% CI]", "p(P−N)", "P−A (pp)", "p(P−A)",
            "P−N net worth ($k) [95% CI]", "P−N value capture [95% CI]", "p(VC)",
        ],
        rows,
        (f"Source: {STRATEGIC.name} ({RUN_TAG}, commit {CANONICAL_COMMIT[:7]}). All 33 conditions run across 50 paired "
         "markets (N = 1,000, 60 rounds; 1.65M founder histories). REAL_* cells use realistic tier-neutral burn (OPS = 1.5725); "
         "BASE_* cells preserve baseline burn continuity (OPS = 0.85). Intervals and p-values are two-sided paired Student-t (df = 49)."),
        align=["left", "left", "right", "right", "right", "right", "right", "right", "right", "right"],
    )


def build_table_7(gps_sum: pd.DataFrame) -> None:
    """Core Suite #6 (50 paired seeds): 23-cell Three-Level GPS Strategic Diffusion,
    Exogenous Adoption-Share & Endogenous Strategic Adoption Table."""
    gps_sum.to_csv(GENDIR / "table7_third_order_gps.csv", index=False)
    panel_labels = {
        "strategic_diffusion": "Panel A: Foresight diffusion",
        "frontier_share_strategic": "Panel B: Share (strategic)",
        "frontier_share_reactive": "Panel C: Share (reactive)",
        "endogenous_strategic_adoption": "Panel D: Endog. strategic adopt",
    }
    rows = []
    for r in gps_sum.itertuples():
        if r.design == "fixed_mixed":
            rows.append([
                r.condition,
                panel_labels[r.panel],
                f"{r.share_prem_pct:.1f}%",
                f"{r.pooled_surv_pct:.1f}",
                fmt_ci(r.surv_pn_pp, r.surv_pn_lo_pp, r.surv_pn_hi_pp, 2, True),
                fmt_p(float(r.surv_pn_p)),
                fmt_ci(r.nw_pn_k, r.nw_pn_lo_k, r.nw_pn_hi_k, 0, True),
                fmt_p(float(r.nw_pn_p)),
                fmt_ci(r.vc_pn, r.vc_pn_lo, r.vc_pn_hi, 3, True),
                fmt_p(float(r.vc_pn_p)),
            ])
        else:
            share_ci = fmt_ci(r.share_prem_pct, r.share_prem_lo_pct, r.share_prem_hi_pct, 1, False)
            pool_ci = fmt_ci(r.pooled_surv_pct, r.pooled_surv_lo_pct, r.pooled_surv_hi_pct, 1, False)
            nw_ci = fmt_ci(r.pooled_nw_m, r.pooled_nw_lo_m, r.pooled_nw_hi_m, 3, False)
            rows.append([
                r.condition,
                panel_labels[r.panel],
                f"{share_ci}%",
                pool_ci,
                "—",
                "—",
                f"Pop ${nw_ci}M",
                "—",
                f"N/B/A={r.share_none_pct:.1f}/{r.share_basic_pct:.1f}/{r.share_adv_pct:.1f}%",
                "—",
            ])
    write_table(
        GENDIR / "table7_third_order_gps.md",
        "Table 7. Core Suite #6: Three-Level GPS Strategic Diffusion, Exogenous Frontier Adoption-Share, and Endogenous Strategic Adoption (50 paired markets per cell)",
        [
            "Condition", "Panel", "Frontier share", "Pooled surv (%)",
            "P−N surv (pp) [95% CI]", "p(P−N)",
            "P−N net worth ($k) [95% CI]", "p(NW)",
            "P−N value capture [95% CI]", "p(VC)",
        ],
        rows,
        (f"Source: {THIRD_ORDER_GPS.name} ({RUN_TAG}, canonical engine commit {CANONICAL_COMMIT[:7]}, src_dirty=false). "
         "All 23 conditions run across 50 paired markets (N = 1,000, 60 rounds; BASE_SEED = 20260425). "
         "Four balanced 25%-Frontier anchor cells (DIFF_25_FRONTIER_ONLY_SELF, DIFF_100_ALL_TIERS, SHARE_STRAT_F25, SHARE_REACT_F25) "
         "match the 50-seed ARC strategic-anticipation suite with live cross-architecture seed-1 replay confirming 0.00e+00 survival "
         "difference and <=1.11e-16 VC difference. Panel D cells use emergent tier selection (100% start at No AI) under symmetric "
         "strategic anticipation (REAL_NF_C8FH and BASE_NF_C8FH, priced and zero-fee), reporting terminal month-60 Frontier share [95% CI], "
         "population survival [95% CI], population mean net worth ($M), and non-Frontier tier shares (paired P−N causal contrasts are "
         "omitted under self-selection). All fixed-tier intervals and p-values are two-sided paired Student-t (df = 49)."),
        align=["left", "left", "right", "right", "right", "right", "right", "right", "right", "right"],
    )


def build_appendix_tables(
    battery: pd.DataFrame,
    ates: pd.DataFrame,
    capacity: pd.DataFrame,
) -> None:
    full = battery.sort_values("mean_te_pp").copy()
    full.to_csv(GENDIR / "appendix_table_A1_full_robustness.csv", index=False)
    holm_n = int(full["holm_family_n"].iloc[0])
    rows = []
    for row in full.itertuples():
        if row.saturation_verification_duplicate:
            verdict = "Saturation probe (excluded from Holm family)"
            p_str = "—"
        else:
            verdict = "Positive" if row.mean_te_pp > 0 else ("Zero" if row.mean_te_pp == 0 else "Negative")
            if not row.holm_significant_05:
                verdict += " (not FWER-significant)"
            p_str = fmt_p(float(row.p_holm_fixed))
        digits = 2 if row.condition in {"NO_INFORMATION_ADVANTAGE_FREE", "SHAM_AI_LABELS_FREE", "NO_CROWDING"} else 1
        rows.append([
            row.condition, row.category.replace("_", " "),
            fmt_ci(row.mean_te_pp, row.ci95_low_pp, row.ci95_high_pp, digits, True),
            p_str, verdict,
        ])
    write_table(
        GENDIR / "appendix_table_A1_full_robustness.md",
        "Appendix Table A1. Full fixed-tier survival battery",
        ["Condition", "Family", "Frontier − No AI (pp)", f"Holm p ({holm_n} unique)", "Direction / verdict"],
        rows,
        ("Estimates are paired means with 95% confidence intervals over 50 markets, sorted by survival effect. "
         f"Holm adjustment covers the {holm_n} unique fixed-tier conditions (excluding 2 bit-identical S1 saturation "
         "verification probes and the emergent-adoption condition)."),
        align=["left", "left", "right", "right", "left"],
    )

    cap = capacity.sort_values(["role", "frontier_effect_pp"]).copy()
    cap.to_csv(GENDIR / "appendix_table_A2_capacity.csv", index=False)
    cap_rows = []
    for _, row in cap.iterrows():
        lo = row.frontier_effect_pp - 1.96 * row.frontier_effect_se_pp
        hi = row.frontier_effect_pp + 1.96 * row.frontier_effect_se_pp
        role_label = (
            "pre-specified structural grid"
            if row.role == "literature_bounded_structural_grid"
            else row.role.replace("_", " ")
        )
        cap_rows.append([
            row.cell, role_label, f"{row['lambda']:.1f}", f"{row.gamma:.1f}", f"{row.kappa:.1f}",
            f"{row.capacity_scale:.2f}", f"{row.capacity_sigma:.2f}", fmt_ci(row.frontier_effect_pp, lo, hi, 1, True),
        ])
    write_table(
        GENDIR / "appendix_table_A2_capacity.md",
        "Appendix Table A2. Capacity-identification sweep",
        ["Cell", "Role", "Penalty strength λ", "Convexity γ", "Threshold κ", "Capacity scale", "Capacity σ", "Frontier − No AI (pp)"],
        cap_rows,
        "Each cell contains 50 paired markets. Intervals are mean ± 1.96 SE.",
        align=["left", "left", "right", "right", "right", "right", "right", "right"],
    )

    ates.to_csv(GENDIR / "appendix_table_A3_baseline_ates.csv", index=False)
    ate_rows = []
    for outcome in ates.outcome.drop_duplicates():
        for tier in AI_TIERS:
            row = ates[(ates.outcome == outcome) & (ates.tier == tier)].iloc[0]
            ate_rows.append([
                outcome, TLAB[tier], "descriptive†" if row.conditional else "ATE",
                f"{row.mean_none:.6g}", fmt_ci(row.ate_paired, row.ate_paired - 1.96 * row.se_paired,
                                                row.ate_paired + 1.96 * row.se_paired, 4, True),
                fmt_p(float(row.p_holm_family)),
            ])
    write_table(
        GENDIR / "appendix_table_A3_baseline_ates.md",
        "Appendix Table A3. Full baseline outcome-family estimates",
        ["Outcome", "Tier", "Estimand", "No-AI mean", "Paired effect [95% CI]", "Holm p"],
        ate_rows,
        ("Effects compare each AI tier with No AI within the same 50 markets. Holm adjustment is within the survival, "
         "economic, and innovation families. †Conditional channel summaries are descriptive."),
    )


def build_appendix_table_a4(ledger_run: pd.DataFrame) -> None:
    """Join the fresh 82ac982 choice-set overlap probe to the Round 3 baseline ledger."""
    overlap = pd.read_csv(CHOICE_PROBE / "choice_set_overlap_summary_p11.csv")
    overlap = overlap.groupby("tier")["jaccard_mean"].mean().reindex(TIERS)
    composition = pd.read_csv(CHOICE_PROBE / "choice_set_composition_p11.csv")
    private_share = composition.groupby("tier")["private_share"].mean().reindex(TIERS)
    concentration = ledger_run.groupby("tier")["top5_share"].mean().reindex(TIERS)
    rows = []
    for tier in TIERS:
        rows.append([
            TLAB[tier], f"{overlap.loc[tier] * 100:.1f}",
            f"{private_share.loc[tier] * 100:.1f}", f"{concentration.loc[tier] * 100:.1f}",
        ])
    write_table(
        GENDIR / "appendix_table_A4_choice_sets.md",
        "Appendix Table A4. Distinct opportunity sets and concentrated investments",
        ["Tier", "Opportunity-set overlap (%)", "Privately discovered share (%)", "Top-five fingerprint share (%)"],
        rows,
        (f"Opportunity-set overlap (pairwise Jaccard) and privately discovered share come from the fresh {CANONICAL_COMMIT[:7]} "
         "three-seed choice-set probe at months 15, 30, 45, and 60. Top-five fingerprint share is computed from the 50 "
         f"Round 3 ({RUN_TAG}) ARC baseline venture ledgers."),
    )


def build_numbers_registry(
    validation: dict[str, object],
    summary: pd.DataFrame,
    led_summary: pd.DataFrame,
    ates: pd.DataFrame,
    battery: pd.DataFrame,
    capacity: pd.DataFrame,
    strat_sum: pd.DataFrame,
    adopt_runs: pd.DataFrame,
    adopt_overall: pd.DataFrame,
    gps_sum: pd.DataFrame,
) -> dict[str, object]:
    uniq = battery[~battery["saturation_verification_duplicate"]]
    grid = capacity[capacity["role"].isin(["literature_bounded_structural_grid", "canonical"])]
    base_sum = summary[summary["condition"] == "BASELINE"].set_index("tier")
    base_led = led_summary.pivot(index="tier", columns="metric", values="mean")
    b_lookup = battery.set_index("condition")
    s_lookup = strat_sum.set_index("condition")
    g_lookup = gps_sum.set_index("condition")
    pb_strat = gps_sum[gps_sum["panel"] == "frontier_share_strategic"]
    a_prem = ates[ates["tier"] == "premium"].set_index("outcome")

    reg = {
        "provenance": {
            "run_tag": RUN_TAG,
            "canonical_commit": CANONICAL_COMMIT,
            "total_simulations": validation["total_simulated_markets"],
            "total_suite_cell_runs": validation["total_suite_cell_runs"],
            "total_founder_histories": validation["total_simulated_markets"] * 1000,
            "seed_replay_checks_passed": validation["seed_replay_checks_passed"],
            "seed_replay_checks_total": validation["seed_replay_checks_total"],
            "seed_replay_max_surv_diff": validation["seed_replay_max_surv_diff"],
        },
        "baseline_tiers": {
            t: {
                "survival_pct": float(base_sum.loc[t, "survival_mean"]) * 100,
                "net_worth_m": float(base_sum.loc[t, "mean_net_worth"]) / 1e6,
                "top_decile_sight_pct": float(base_led.loc[t, "sight_pct"]),
                "realized_return_x": float(base_led.loc[t, "realized_return"]),
                "top5_fingerprint_share_pct": float(base_led.loc[t, "top5_share"]),
            }
            for t in TIERS
        },
        "baseline_frontier_ates": {
            out: {
                "mean_none": float(a_prem.loc[out, "mean_none"]),
                "ate_paired": float(a_prem.loc[out, "ate_paired"]),
                "se_paired": float(a_prem.loc[out, "se_paired"]),
                "p_holm_family": float(a_prem.loc[out, "p_holm_family"]),
            }
            for out in [
                "survived", "net_worth", "invest_roic", "value_capture_mean",
                "innovation_count", "innovation_success_count", "new_combinations_created", "niches_discovered",
            ]
        },
        "expanded_fixed_battery": {
            "total_fixed_rows": len(battery),
            "unique_holm_family_n": len(uniq),
            "excluded_saturation_probes": int(battery["saturation_verification_duplicate"].sum()),
            "unique_negative_count": int((uniq["mean_te_pp"] < 0).sum()),
            "unique_holm_sig_negative_count": int(((uniq["mean_te_pp"] < 0) & uniq["holm_significant_05"]).sum()),
            "unique_holm_sig_positive_count": int(((uniq["mean_te_pp"] > 0) & uniq["holm_significant_05"]).sum()),
            "key_conditions_pp": {
                c: {
                    "mean_te_pp": float(b_lookup.loc[c, "mean_te_pp"]),
                    "ci95_low_pp": float(b_lookup.loc[c, "ci95_low_pp"]),
                    "ci95_high_pp": float(b_lookup.loc[c, "ci95_high_pp"]),
                    "p_holm": float(b_lookup.loc[c, "p_holm_fixed"]),
                }
                for c in [
                    "BASELINE", "SHAM_AI_LABELS_FREE", "NO_INFORMATION_ADVANTAGE_FREE",
                    "FREE_AI", "NO_AI_ERRORS", "NO_CROWDING", "NO_RETURN_DILUTION",
                    "SCARCITY_CEILING_HARD", "HEAVY_TAIL_RETURNS_LINEAR",
                    "NO_FORECAST_MISS_LEARNING", "NO_COMPETITION_OPCOST",
                    "OPEN_ACTION_PIVOT", "ALL_STRATEGY_COMPLEMENT", "ALL_STRATEGY_COMPOSITE",
                    "CAPACITY_AWARE_SELECTION", "FRONTIER_EXEC_5X", "ALL_FAVORABLE_TO_FRONTIER",
                ]
            },
        },
        "capacity_identification": {
            "total_cells": len(capacity),
            "structural_grid_27_negative": int((grid["frontier_effect_pp"] < 0).sum()),
            "structural_grid_range_pp": [float(grid["frontier_effect_pp"].min()), float(grid["frontier_effect_pp"].max())],
            "canonical_ik_pp": float(capacity.loc[capacity["cell"] == "CANONICAL_IK", "frontier_effect_pp"].iloc[0]),
            "capacity_aware_selection_pp": float(capacity.loc[capacity["cell"] == "CAPACITY_AWARE_SELECTION", "frontier_effect_pp"].iloc[0]),
        },
        "strategic_anticipation_50seed": {
            "total_cells": len(strat_sum),
            "negative_vc_cells": int((strat_sum["vc_pn"] < 0).sum()),
            "positive_vc_cells": list(strat_sum.loc[strat_sum["vc_pn"] > 0, "condition"]),
            "cells": {
                c: {
                    "pooled_surv": float(s_lookup.loc[c, "pooled_surv"]),
                    "surv_pn": float(s_lookup.loc[c, "surv_pn"]),
                    "surv_pn_lo": float(s_lookup.loc[c, "surv_pn_lo"]),
                    "surv_pn_hi": float(s_lookup.loc[c, "surv_pn_hi"]),
                    "surv_pn_p": float(s_lookup.loc[c, "surv_pn_p"]),
                    "surv_pa": float(s_lookup.loc[c, "surv_pa"]),
                    "surv_pa_p": float(s_lookup.loc[c, "surv_pa_p"]),
                    "nw_pn_k": float(s_lookup.loc[c, "nw_pn"]),
                    "nw_pn_p": float(s_lookup.loc[c, "nw_pn_p"]),
                    "vc_pn": float(s_lookup.loc[c, "vc_pn"]),
                    "vc_pn_p": float(s_lookup.loc[c, "vc_pn_p"]),
                    "sight_pn": float(s_lookup.loc[c, "sight_pn"]),
                    "sat_pn": float(s_lookup.loc[c, "sat_pn"]),
                    "fc_cor_prem": None if pd.isna(s_lookup.loc[c, "fc_cor_prem"]) else float(s_lookup.loc[c, "fc_cor_prem"]),
                    "fc_cor_none": None if pd.isna(s_lookup.loc[c, "fc_cor_none"]) else float(s_lookup.loc[c, "fc_cor_none"]),
                }
                for c in strat_sum["condition"]
            },
        },
        "adoption_baseline_month60": {
            "tier_shares_pct": {
                t: float(adopt_runs[(adopt_runs.condition == "ADOPT_BASELINE") & (adopt_runs.tier == t)]["tier_share"].mean() * 100)
                for t in TIERS
            },
            "population_survival_pct": float(adopt_overall[adopt_overall.condition == "ADOPT_BASELINE"]["population_survival"].mean() * 100),
        },
        "third_order_gps_50seed": {
            "total_cells": len(gps_sum),
            "unique_new_cells": 19,
            "arc_anchor_cells": 4,
            "panel_b_vc_min": float(pb_strat["vc_pn"].min()),
            "panel_b_vc_max": float(pb_strat["vc_pn"].max()),
            "panel_b_vc_p_max": float(pb_strat["vc_pn_p"].max()),
            "panel_a_cross_noai_gain_pp": float(g_lookup.loc["DIFF_100_ALL_TIERS", "surv_none_pct"] - g_lookup.loc["DIFF_25_FRONTIER_ONLY_CROSS", "surv_none_pct"]),
            "cells": {
                c: {
                    "panel": str(g_lookup.loc[c, "panel"]),
                    "design": str(g_lookup.loc[c, "design"]),
                    "share_none_pct": float(g_lookup.loc[c, "share_none_pct"]),
                    "share_basic_pct": float(g_lookup.loc[c, "share_basic_pct"]),
                    "share_adv_pct": float(g_lookup.loc[c, "share_adv_pct"]),
                    "share_prem_pct": float(g_lookup.loc[c, "share_prem_pct"]),
                    "share_prem_lo_pct": float(g_lookup.loc[c, "share_prem_lo_pct"]),
                    "share_prem_hi_pct": float(g_lookup.loc[c, "share_prem_hi_pct"]),
                    "alive_share_prem_pct": float(g_lookup.loc[c, "alive_share_prem_pct"]),
                    "pooled_surv_pct": float(g_lookup.loc[c, "pooled_surv_pct"]),
                    "pooled_nw_m": float(g_lookup.loc[c, "pooled_nw_m"]),
                    "surv_none_pct": float(g_lookup.loc[c, "surv_none_pct"]),
                    "surv_prem_pct": float(g_lookup.loc[c, "surv_prem_pct"]),
                    "surv_pn_pp": None if pd.isna(g_lookup.loc[c, "surv_pn_pp"]) else float(g_lookup.loc[c, "surv_pn_pp"]),
                    "surv_pn_lo_pp": None if pd.isna(g_lookup.loc[c, "surv_pn_lo_pp"]) else float(g_lookup.loc[c, "surv_pn_lo_pp"]),
                    "surv_pn_hi_pp": None if pd.isna(g_lookup.loc[c, "surv_pn_hi_pp"]) else float(g_lookup.loc[c, "surv_pn_hi_pp"]),
                    "surv_pn_p": None if pd.isna(g_lookup.loc[c, "surv_pn_p"]) else float(g_lookup.loc[c, "surv_pn_p"]),
                    "surv_pa_pp": None if pd.isna(g_lookup.loc[c, "surv_pa_pp"]) else float(g_lookup.loc[c, "surv_pa_pp"]),
                    "surv_pa_p": None if pd.isna(g_lookup.loc[c, "surv_pa_p"]) else float(g_lookup.loc[c, "surv_pa_p"]),
                    "nw_pn_k": None if pd.isna(g_lookup.loc[c, "nw_pn_k"]) else float(g_lookup.loc[c, "nw_pn_k"]),
                    "nw_pn_p": None if pd.isna(g_lookup.loc[c, "nw_pn_p"]) else float(g_lookup.loc[c, "nw_pn_p"]),
                    "vc_pn": None if pd.isna(g_lookup.loc[c, "vc_pn"]) else float(g_lookup.loc[c, "vc_pn"]),
                    "vc_pn_p": None if pd.isna(g_lookup.loc[c, "vc_pn_p"]) else float(g_lookup.loc[c, "vc_pn_p"]),
                }
                for c in gps_sum["condition"]
            },
        },
    }
    (GENDIR / "r3_numbers_registry.json").write_text(json.dumps(reg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return reg


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_source_manifest(validation: dict[str, object], exhibit_data: dict[str, object]) -> None:
    source_paths = list(SOURCE_FILES) + sorted((EXPANDED / "venture_panel").glob("BASELINE_run*_ledger.csv"))
    output_paths = sorted(
        p for p in list(FIGDIR.glob("*")) + list(GENDIR.glob("*"))
        if p.is_file() and p.name not in {"results_r3_arc_manifest.json", "VERIFICATION_MANIFEST.md"}
    )

    payload = {
        "schema_version": 2,
        "package_tag": PACKAGE_TAG,
        "run_tag": RUN_TAG,
        "canonical_commit": CANONICAL_COMMIT,
        "venue": "Entrepreneurship Theory and Practice",
        "medium": "dual-safe color with grayscale-redundant position, shape, and luminance encodings",
        "validation": validation,
        "exhibit_data": exhibit_data,
        "figures": [
            "fig1_baseline_paradox", "fig2_channel_split", "fig3_robustness_boundaries",
            "fig4_adoption_equilibrium", "fig5_strategic_anticipation_ladder",
            "fig6_third_order_gps_thresholds",
            "figA1_created_concentration", "figA2_capacity_grid",
            "figA3_performativity_strategic", "figA4_strategic_mechanism_profiles",
        ],
        "tables": [
            "table1_baseline_gradient", "table2_channel_effects", "table3_robustness_boundaries",
            "table4_new_probes", "table5_adoption", "table6_strategic_anticipation",
            "table7_third_order_gps",
            "appendix_table_A1_full_robustness", "appendix_table_A2_capacity",
            "appendix_table_A3_baseline_ates", "appendix_table_A4_choice_sets",
        ],
        "sources": [
            {"path": str(p.relative_to(PROJECT)), "bytes": p.stat().st_size, "sha256": _sha256(p)}
            for p in source_paths
        ],
        "generated_outputs": [
            {"path": str(p.relative_to(PROJECT)), "bytes": p.stat().st_size, "sha256": _sha256(p)}
            for p in output_paths
        ],
    }
    (GENDIR / "results_r3_arc_manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    validation = validate_inputs()
    _, ledger_run = load_ledger()
    led_summary = ledger_summary(ledger_run)
    led_summary.to_csv(GENDIR / "baseline_ledger_metrics.csv", index=False)

    summary, fixed_run, effects, outcome_effects = load_fixed_data()
    adoption_effects = pd.read_csv(ADOPTION / "reviewer_suite_paired_treatment_effects.csv")
    supplemental_effects = adoption_effects[
        (adoption_effects.tier == "premium") & (adoption_effects.condition == "WEALTH_SCALED_COMPUTE")
    ]
    ates = add_holm_to_ates(pd.read_csv(EXPANDED / "ates_BASELINE.csv"))
    battery = add_holm_to_survival_battery(effects)
    battery_for_figure = pd.concat([battery, supplemental_effects], ignore_index=True)
    adoption_outcomes = pd.read_csv(ADOPTION / "reviewer_suite_paired_outcome_effects.csv")
    outcome_effects_for_table = pd.concat(
        [outcome_effects, adoption_outcomes[adoption_outcomes.condition == "WEALTH_SCALED_COMPUTE"]],
        ignore_index=True,
    )
    capacity = pd.read_csv(CAPACITY / "capacity_identification_summary.csv")
    perf = pd.read_csv(ANALYSIS / "performativity" / "performative_vs_baseline_paired_deltas.csv")
    posthoc = pd.read_csv(ANALYSIS / "strategic_posthoc" / "posthoc_frontier_paired_effects.csv")
    strat_sum = pd.read_csv(ANALYSIS / "strategic_anticipation" / "strategic_anticipation_summary.csv")
    strat_per_run = pd.read_csv(STRATEGIC / "strategic_anticipation_per_run.csv")
    gps_sum = pd.read_csv(THIRD_ORDER_GPS / "third_order_gps_summary.csv")
    adopt_runs, adopt_overall = adoption_run_outcomes()
    adopt_overall.to_csv(GENDIR / "adoption_population_outcomes.csv", index=False)

    # 10 Publication-grade figures (6 main + 4 appendix)
    main_figure_1(summary, led_summary)
    main_figure_2(ates)
    main_figure_3(battery_for_figure)
    main_figure_4(adopt_runs, adopt_overall)
    main_figure_5(strat_sum)
    main_figure_6(gps_sum, adopt_runs)
    appendix_figure_a1(ledger_run)
    appendix_figure_a2(capacity)
    appendix_figure_a3(perf, posthoc)
    appendix_figure_a4(strat_per_run)

    # 11 Editable tables + CSV companions
    build_table_1(summary, fixed_run, ledger_run)
    build_table_2(ates)
    build_table_3(outcome_effects_for_table)
    build_table_4(perf, posthoc)
    build_table_5(adopt_runs, adopt_overall)
    build_table_6(strat_sum)
    build_table_7(gps_sum)
    build_appendix_tables(battery, ates, capacity)
    build_appendix_table_a4(ledger_run)

    reg = build_numbers_registry(
        validation, summary, led_summary, ates, battery, capacity, strat_sum, adopt_runs, adopt_overall, gps_sum
    )
    exhibit_data = {
        "fixed_survival_conditions_total": reg["expanded_fixed_battery"]["total_fixed_rows"],
        "fixed_survival_conditions_unique": reg["expanded_fixed_battery"]["unique_holm_family_n"],
        "fixed_survival_conditions_negative": reg["expanded_fixed_battery"]["unique_negative_count"],
        "fixed_negative_conditions_holm_significant": reg["expanded_fixed_battery"]["unique_holm_sig_negative_count"],
        "capacity_grid_cells_negative": reg["capacity_identification"]["structural_grid_27_negative"],
        "capacity_grid_range_pp": reg["capacity_identification"]["structural_grid_range_pp"],
        "strategic_negative_vc_cells": reg["strategic_anticipation_50seed"]["negative_vc_cells"],
        "strategic_positive_vc_cells": reg["strategic_anticipation_50seed"]["positive_vc_cells"],
        "third_order_gps_total_cells": reg["third_order_gps_50seed"]["total_cells"],
        "third_order_gps_panel_b_vc_range": [
            reg["third_order_gps_50seed"]["panel_b_vc_min"],
            reg["third_order_gps_50seed"]["panel_b_vc_max"],
        ],
        "endogenous_strategic_frontier_share_pct": {
            c: reg["third_order_gps_50seed"]["cells"][c]["share_prem_pct"]
            for c in [
                "ADOPT_STRAT_REAL_C8FH",
                "ADOPT_STRAT_REAL_C8FH_FREE",
                "ADOPT_STRAT_BASE_C8FH",
                "ADOPT_STRAT_BASE_C8FH_FREE",
            ]
        },
    }
    write_source_manifest(validation, exhibit_data)
    print(json.dumps({"validation": validation, "exhibit_data": exhibit_data,
                      "figdir": str(FIGDIR), "gendir": str(GENDIR)}, indent=2))


if __name__ == "__main__":
    main()
