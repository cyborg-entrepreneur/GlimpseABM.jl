#!/usr/bin/env python3
"""Build the versioned ETP Results exhibits and tables from the complete ARC run.

This script is the single production consumer for the July 20, 2026 Flux run.
It reads persisted ARC aggregates and the 50 baseline venture ledgers, validates
the production contracts used by the manuscript, and writes a new versioned
package.  Existing manuscript figures and generated tables are never replaced.

Canonical inputs
----------------
* expanded suite: 82 fixed-tier + 1 emergent condition x 50 paired markets
* endogenous-adoption suite: 14 conditions x 50 paired markets
* capacity-identification suite: 33 cells x 50 paired markets
* exploratory strategic post hoc suite: 9 conditions x 50 paired markets

Outputs
-------
* manuscript/figures/results_v11_design_corrected_20260927/ (4 main + 3 appendix figures)
* manuscript/generated/results_v11_design_corrected_20260927/ (editable table sources)
* results_v11_arc_manifest.json (source hashes, validations, and exhibit map)

The main figures use the scholarly-visualization skill's dual-safe style and
ETP's 300-dpi Word-submission adapter.  PDF companions are retained for review.
"""

from __future__ import annotations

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

RUN_TAG = "flux_full_20260720_v1"
PACKAGE_TAG = "results_v11_design_corrected_20260927"
EXPANDED = RESULTS / f"reviewer_robustness_flux_full_{RUN_TAG}"
ADOPTION = RESULTS / f"reviewer_adoption_flux_full_{RUN_TAG}"
CAPACITY = RESULTS / f"capacity_identification_pure_ik_{RUN_TAG}"
POSTHOC = RESULTS / f"posthoc_strategic_flux_full_{RUN_TAG}"
ANALYSIS = RESULTS / f"flux_full_arc_analysis_{RUN_TAG}"
P11 = RESULTS / "reviewer_robustness_20260610_004356" / "analysis"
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
    CAPACITY / "run_provenance.csv",
    CAPACITY / "capacity_identification_manifest.csv",
    CAPACITY / "capacity_identification_summary.csv",
    POSTHOC / "run_provenance.csv",
    POSTHOC / "posthoc_condition_manifest.csv",
    POSTHOC / "posthoc_paired_effects.csv",
    ANALYSIS / "provenance_validation.csv",
    ANALYSIS / "core" / "validation_checks.csv",
    ANALYSIS / "core" / "baseline_causal_chain.csv",
    ANALYSIS / "core" / "frontier_effects_all.csv",
    ANALYSIS / "performativity" / "performative_paired_outcomes.csv",
    ANALYSIS / "performativity" / "performative_vs_baseline_paired_deltas.csv",
    ANALYSIS / "performativity" / "performative_validation_checks.csv",
    ANALYSIS / "strategic_posthoc" / "posthoc_frontier_paired_effects.csv",
    ANALYSIS / "strategic_posthoc" / "posthoc_strategic_validation_checks.csv",
    P11 / "choice_set_overlap_summary_p11.csv",
    P11 / "choice_set_composition_p11.csv",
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
    """Holm family-wise adjusted p-values, monotone in ordered raw p-values."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def t_pvalue(mean: pd.Series, sd: pd.Series, n: pd.Series) -> np.ndarray:
    se = sd.astype(float) / np.sqrt(n.astype(float))
    stat = np.divide(
        np.abs(mean.astype(float)), se,
        out=np.full(len(mean), np.inf, dtype=float), where=se.to_numpy() != 0,
    )
    return 2 * student_t.sf(stat, n.astype(int) - 1)


def fmt_p(value: float) -> str:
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

    exp_manifest = pd.read_csv(EXPANDED / "reviewer_suite_manifest.csv")
    ado_manifest = pd.read_csv(ADOPTION / "reviewer_suite_manifest.csv")
    cap_manifest = pd.read_csv(CAPACITY / "capacity_identification_manifest.csv")
    post_manifest = pd.read_csv(POSTHOC / "posthoc_condition_manifest.csv")
    expected = [("expanded", exp_manifest, 83), ("adoption", ado_manifest, 14),
                ("capacity", cap_manifest, 33), ("posthoc", post_manifest, 9)]
    for label, frame, count in expected:
        if len(frame) != count:
            raise AssertionError(f"{label}: expected {count} design cells, found {len(frame)}")

    for suite, path, condition_col in [
        ("expanded", EXPANDED / "reviewer_suite_per_run.csv", "condition"),
        ("adoption", ADOPTION / "reviewer_suite_per_run.csv", "condition"),
    ]:
        d = pd.read_csv(path, usecols=[condition_col, "tier", "run_idx"])
        counts = d.groupby([condition_col, "tier"])["run_idx"].nunique()
        if not (counts == 50).all():
            raise AssertionError(f"{suite}: not every condition-tier cell contains 50 paired runs")

    for label, path in [
        ("core", ANALYSIS / "core" / "validation_checks.csv"),
        ("performativity", ANALYSIS / "performativity" / "performative_validation_checks.csv"),
        ("posthoc", ANALYSIS / "strategic_posthoc" / "posthoc_strategic_validation_checks.csv"),
        ("provenance", ANALYSIS / "provenance_validation.csv"),
    ]:
        d = pd.read_csv(path)
        status_col = next((c for c in d.columns if c.lower() in {"status", "result", "passed", "pass"}), None)
        if status_col is None:
            raise AssertionError(f"{label}: cannot locate status column in {path.name}")
        values = d[status_col].astype(str).str.lower().str.strip()
        okay = values.isin({"pass", "passed", "true", "1"})
        if not okay.all():
            raise AssertionError(f"{label}: failed production validation rows: {d.loc[~okay].to_dict('records')}")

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

    baseline = te.loc[te["condition"] == "BASELINE"].iloc[0]
    core = pd.read_csv(ANALYSIS / "core" / "frontier_effects_all.csv")
    core_base = core.loc[core["condition"] == "BASELINE"].iloc[0]
    core_effect_col = next(c for c in core.columns if c in {"frontier_effect_pp", "mean_te_pp"})
    if not math.isclose(float(baseline.mean_te_pp), float(core_base[core_effect_col]), abs_tol=1e-10):
        raise AssertionError("baseline effect mismatch between suite and final ARC analysis")

    return {
        "expanded_conditions": len(exp_manifest),
        "expanded_fixed_conditions": int((exp_manifest.design == "fixed_mixed").sum()),
        "expanded_emergent_conditions": int((exp_manifest.design == "emergent").sum()),
        "adoption_conditions": len(ado_manifest),
        "capacity_cells": len(cap_manifest),
        "posthoc_conditions": len(post_manifest),
        "paired_markets_per_cell": 50,
        "total_simulated_markets": 50 * (83 + 14 + 33 + 9),
        "baseline_frontier_survival_effect_pp": float(baseline.mean_te_pp),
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
    per_run = per_run.merge(topq, on=["run_idx", "tier"], validate="one_to_one")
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
    # Exclude bit-identical S1 saturation verification probes from the unique
    # Holm family-wise adjustment so FRONTIER_STRATEGY_CONSENSUS is not triple-counted.
    is_sat_dup = d["condition"].isin(SATURATION_VERIFICATION_DUPLICATES)
    if "category" in d.columns:
        is_sat_dup = is_sat_dup | (d["category"] == "saturation_verification")
    d["saturation_verification_duplicate"] = is_sat_dup
    d["p_holm_fixed"] = np.nan
    unique_mask = ~is_sat_dup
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
            label = f"{mean[i]:.{digits}f}"
            ax.annotate(label, (x[i], mean[i]), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=7.2, color=st["color"], fontweight="bold" if tier == "premium" else None)
        ax.set_xticks(x); ax.set_xticklabels([TLAB[t] for t in TIERS], rotation=25, ha="right")
        ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=9.2)
        clean(ax); panel(ax, chr(ord("a") + j))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    save_figure(
        fig,
        "fig1_baseline_paradox",
        claim="Frontier AI raises ex ante selection of high-latent-value opportunities while lowering realized investment yield and five-year survival.",
        source=f"{EXPANDED.name}: 50 BASELINE venture ledgers and reviewer_suite_summary.csv.",
        caption=("Figure 1. The paradox of future knowledge in the fixed-tier baseline. Panels report (a) the share of "
                 "matured investments above the pooled 90th percentile of latent value, (b) realized return per matured "
                 "investment, and (c) five-year survival. Points are tier means across 50 paired markets. Whiskers are "
                 "95% confidence intervals across markets; dotted lines mark the no-AI mean."),
        alt=("Three tier-gradient panels. Top-decile selection rises from "
             f"{values_for_alt['sight_pct'][0]:.1f}% for No AI to {values_for_alt['sight_pct'][3]:.1f}% for Frontier, "
             f"while realized return falls from {values_for_alt['realized_return'][0]:.3f}x to "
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
        source=f"{EXPANDED.name}/ates_BASELINE.csv (paired estimates, 50 markets).",
        caption=("Figure 2. The same treatment produces opposite gradients across channels. Panel (a) reports paired "
                 "effects versus no AI for four innovation outcomes. Panel (b) reports paired effects for four "
                 "market-mediated outcomes. The categorical x-axis is the same in every facet. Points are paired "
                 "within-market means and whiskers are 95% confidence intervals over 50 paired markets. Hit rate is conditional on an "
                 "innovation attempt; R&D return, investment return, and value capture are conditional channel "
                 "summaries and are descriptive rather than clean average treatment effects."),
        alt=("Eight small-multiple tier gradients. Innovation attempts, successes, hit rate, and R&D return rise toward "
             "Frontier. Investment return, value capture, wealth multiple, and survival remain near or above the no-AI "
             "benchmark through the middle tiers and then fall sharply at Frontier."),
        uncertainty="Paired 95% normal intervals over 50 markets for each AI tier minus the no-AI tier.",
        styles={tier: TSTY[tier] for tier in AI_TIERS},
    )


ROBUSTNESS_GROUPS = {
    "Rival explanations and adaptive responses": [
        ("FRONTIER_PUBLIC_OMNISCIENCE", "Near-omniscient public coverage"),
        ("FRONTIER_REASONING_NO_ERROR", "Near-error-free frontier reasoning"),
        ("NO_AI_ERRORS", "No hallucination/overconfidence"),
        ("AI_COST_2X", "AI cost doubled"),
        ("OPEN_ACTION_AGI_NATIVE_MARKET", "Frontier-native open action"),
        ("SHARED_AI_ERRORS", "Fully shared AI errors"),
        ("WEALTH_SCALED_COMPUTE", "Wealth-scaled compute"),
        ("FRONTIER_STRATEGY_COMPOSITE", "Frontier strategy composite"),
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
        2, 1, figsize=(7.5, 7.3), sharex=True,
        gridspec_kw={"height_ratios": [1.55, 1.0]},
    )
    fig.subplots_adjust(left=0.365, right=0.985, bottom=0.09, top=0.95, hspace=0.40)
    baseline = lookup.loc["BASELINE"]
    placebos = {"SHAM_AI_LABELS_FREE", "NO_INFORMATION_ADVANTAGE_FREE"}
    for j, (title, configured) in enumerate(ROBUSTNESS_GROUPS.items()):
        ax = axes[j]
        rows = [(key, label, lookup.loc[key]) for key, label in configured]
        rows = sorted(rows, key=lambda item: float(item[2].mean_te_pp))
        y = np.arange(len(rows))
        ax.axvspan(float(baseline.ci95_low_pp), float(baseline.ci95_high_pp), color=EMPH, alpha=0.12, zorder=0)
        ax.axvline(float(baseline.mean_te_pp), color=EMPH, lw=1.0, ls="--", zorder=1)
        ax.axvline(0, color=REF, lw=0.8, ls=(0, (2, 2)), zorder=1)
        for yi, (condition, _, row) in zip(y, rows):
            hollow = condition in placebos
            ax.plot([row.ci95_low_pp, row.ci95_high_pp], [yi, yi], color=ERRBAR, lw=0.9, zorder=2)
            ax.scatter(row.mean_te_pp, yi, s=30, marker="o", edgecolor=FOCAL,
                       facecolor="white" if hollow else FOCAL, linewidth=0.9, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([label for _, label, _ in rows], fontsize=7.4)
        ax.set_title(title, loc="left", fontsize=9.0)
        if j == 1:
            ax.set_xlabel("Frontier − No AI survival (percentage points)")
        clean(ax); panel(ax, chr(ord("a") + j))
    axes[0].set_xlim(-36, 9)
    save_figure(
        fig,
        "fig3_robustness_boundaries",
        claim="The frontier survival deficit survives major rival-explanation and adaptation tests, approaches zero only with a large execution moat, and reverses only in the deliberately extreme all-favorable boundary.",
        source=(f"{EXPANDED.name} and {ADOPTION.name} reviewer_suite_paired_treatment_effects.csv "
                "(50 paired markets per condition; wealth-scaled compute is a fixed-tier supplemental cell)."),
        caption=("Figure 3. Rival explanations, adaptive responses, and the appropriation boundary. Each point is the "
                 "paired Frontier-minus-No-AI five-year survival difference within one fixed-tier condition; whiskers "
                 "are 95% confidence intervals over 50 paired markets per condition. The dashed vermillion line and light band mark the canonical baseline "
                 "estimate and interval. Rows are sorted by effect within each theory-defined panel. Hollow markers "
                 "identify capability-removal placebos. Moving right means that a condition attenuates the frontier "
                 "deficit; crossing zero means it closes or reverses the gap."),
        alt=("Two forest plots on a common scale. More accurate or complete frontier reasoning and removal of hallucination and overconfidence "
             "make the survival deficit more negative. Free AI, no crowding, and removal of the information advantage "
             "move it toward zero. A rising execution moat progressively closes the gap; the five-times moat crosses "
             "zero and the extreme all-favorable condition is positive."),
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
ADOPT_PLOT_LABELS = {
    **ADOPT_LABELS,
    "ADOPT_ERROR_FREE": "No halluc./overconf.",
}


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
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.5, 4.2), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.52})
    x = np.arange(len(ADOPT_CONDITIONS)); bottom = np.zeros(len(x))
    for tier in TIERS:
        vals = []
        for condition in ADOPT_CONDITIONS:
            vals.append(adopt_runs[(adopt_runs.condition == condition) & (adopt_runs.tier == tier)]["tier_share"].mean() * 100)
        a1.bar(x, vals, bottom=bottom, width=0.72, color=TCOL[tier], label=TLAB[tier],
               edgecolor="white", linewidth=0.4)
        bottom += np.asarray(vals)
    a1.set_xticks(x); a1.set_xticklabels([ADOPT_PLOT_LABELS[c] for c in ADOPT_CONDITIONS], rotation=38, ha="right", fontsize=7.1)
    a1.set_ylim(0, 100); a1.set_ylabel("Mean final tier share (%)")
    a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.0,
              frameon=False, handlelength=1.0, columnspacing=0.9)
    clean(a1); panel(a1, "a")

    estimates = []
    for condition in ADOPT_CONDITIONS:
        mean, lo, hi = sample_ci(overall[overall.condition == condition]["population_survival"], scale=100)
        estimates.append((condition, mean, lo, hi))
    y = np.arange(len(estimates))[::-1]
    for yi, (_, mean, lo, hi) in zip(y, estimates):
        a2.plot([lo, hi], [yi, yi], color=ERRBAR, lw=0.9)
        a2.scatter(mean, yi, color=FOCAL, marker="D", s=28, edgecolor="white", linewidth=0.6, zorder=3)
    a2.set_yticks(y); a2.set_yticklabels([ADOPT_PLOT_LABELS[c] for c, *_ in estimates], fontsize=7.4)
    a2.set_xlabel("Population five-year survival (%)")
    a2.set_xlim(30, 94)
    clean(a2); panel(a2, "b"); a2.set_title("Population outcome at month 60", loc="left", fontsize=9.0)
    save_figure(
        fig,
        "fig4_adoption_equilibrium",
        claim="When founders can revise tier choice, the month-60 tier composition is concentrated in Basic and Advanced AI; population outcomes remain sensitive to the modeled market conditions.",
        source=f"{ADOPTION.name}/reviewer_suite_per_run.csv (50 markets per adoption condition).",
        caption=("Figure 4. Endogenous adoption outcomes at month 60. Panel (a) reports the mean final "
                 "tier composition after founders repeatedly update tier choice from experienced returns, posted prices, "
                 "and peer signals. Panel (b) reports population-wide five-year survival in the same conditions, with "
                 "95% confidence intervals across 50 markets. These are terminal descriptions after endogenous sorting, "
                 "not causal effects of tier assignment or tests of equilibrium convergence."),
        alt=("Nine stacked bars show that Basic and Advanced AI hold most final adoption share in nearly every condition, "
             "while Frontier remains a small share except when AI is free. A companion dot plot shows population survival "
             "is highest without crowding and lowest when hallucination and overconfidence are removed."),
        uncertainty="Panel-a shares are month-60 market means; panel-b whiskers are 95% normal intervals across 50 markets. Tier-specific comparisons after sorting are descriptive.",
        styles=TSTY,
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
    a1.set_ylim(0, 100); a1.set_ylabel("Share of matured investments (%)")
    fig.legend(handles, [label for label, _, _ in stack], loc="upper center", bbox_to_anchor=(0.5, 0.99),
               fontsize=7.2, ncol=3, frameon=False, handlelength=1.2, columnspacing=1.2)
    clean(a1); panel(a1, "a")

    for i, tier in enumerate(TIERS):
        mean, lo, hi = sample_ci(ledger_run[ledger_run.tier == tier]["top5_share"], scale=100)
        st = TSTY[tier]
        a2.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], fmt=st["marker"], ms=st["markersize"],
                    color=st["color"], mfc=st["color"], mec="white", mew=0.7,
                    ecolor=ERRBAR, elinewidth=0.8, capsize=2.5)
        a2.annotate(f"{mean:.1f}", (i, mean), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=7.2, color=st["color"])
    a2.set_xticks(x); a2.set_xticklabels([TLAB[t] for t in TIERS], rotation=25, ha="right")
    a2.set_ylabel("Top-five fingerprint share (%)")
    clean(a2); panel(a2, "b")
    save_figure(
        fig,
        "figA1_created_concentration",
        claim="Frontier founders primarily enter niches created by others, yet their realized investments concentrate on a much smaller set of opportunity fingerprints.",
        source=f"{EXPANDED.name}: 50 BASELINE venture ledgers.",
        caption=("Appendix Figure A1. Created opportunities and realized investment concentration. Panel (a) decomposes "
                 "matured investments by opportunity origin. Panel (b) reports the within-market share of each tier's "
                 "investments placed on its five most-used opportunity fingerprints; whiskers are 95% confidence intervals "
                 "over 50 paired markets."),
        alt=("Frontier investments are mostly in opportunities created by other founders and only rarely in the focal "
             "founder's own creations. Frontier places about 29.5 percent of matured investments on its five most-used "
             "opportunity fingerprints, versus about 10.7 to 11.3 percent for lower tiers."),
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
    vmin, vmax = grid.frontier_effect_pp.min(), grid.frontier_effect_pp.max()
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
        source=f"{CAPACITY.name}/capacity_identification_summary.csv (50 paired markets per cell).",
        caption=("Appendix Figure A2. Structural capacity-identification grid. Each cell is the paired Frontier-minus-No-AI "
                 "five-year survival difference for one combination of penalty strength (lambda), convexity (gamma), "
                 "and the oversubscription threshold (kappa). Values are percentage points over 50 paired markets. "
                 "The common scale shows that every pre-specified structural cell remains negative."),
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
            ax.legend(loc="upper left", fontsize=7.2, frameon=False)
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
        hollow = row.condition in {"MANIPULATION_AMPLIFY", "MANIPULATION_DECOY"}
        ax.scatter(row.survival_delta_pp, yi, s=30, marker="o", edgecolor=FOCAL,
                   facecolor="white" if hollow else FOCAL, linewidth=0.9, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([labels[c] for c in d.condition], fontsize=6.9)
    ax.set_xlabel("Survival change vs matched control (pp)")
    ax.set_title("Exploratory strategic probes", loc="left", fontsize=8.4)
    clean(ax); panel(ax, "c")
    save_figure(
        fig,
        "figA3_performativity_strategic",
        claim="Common performed demand improves absolute survival for both no-AI and frontier founders without closing their relative gap; the appropriable implementation is null, while strategic targeting harms frontier survival but manipulation alone does not.",
        source=(f"{ANALYSIS.name}/performativity/performative_vs_baseline_paired_deltas.csv and "
                f"strategic_posthoc/posthoc_frontier_paired_effects.csv (50 paired markets per condition)."),
        caption=("Appendix Figure A3. Performativity and exploratory strategic counterfactuals. Panels (a) and (b) show "
                 "No-AI and Frontier survival changes from their canonical baselines as performed-demand elasticity increases; "
                 "whiskers are paired 95% confidence intervals over 50 paired markets per condition. Panel (c) shows frontier survival changes relative to "
                 "each strategic condition's declared matched control. Hollow markers identify estimates whose interval "
                 "includes zero. Because the strong-target placebo directs attention toward already capable agents, its "
                 "large negative effect is consistent with a broader concentration mechanism rather than one unique to "
                 "weak-agent predation."),
        alt=("Common performed demand raises survival for both No AI and Frontier as elasticity increases. Appropriable "
             "performed demand produces changes centered near zero for both tiers. In strategic probes, targeting and "
             "targeting plus decoy lower Frontier survival; signal amplification and decoy manipulation alone cross zero."),
        uncertainty="Paired 95% normal intervals over 50 markets per condition; strategic probes are exploratory post hoc comparisons against declared matched controls.",
        styles={"No AI": TSTY["none"], "Frontier": TSTY["premium"]},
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
        ("*Note.* Panel A reports tier means; brackets are 95% confidence intervals across 50 markets. Top-decile "
         "selection is the share of matured investments above the pooled 90th percentile of latent value. Panel B "
         "reports No-AI and Frontier means followed by the paired Frontier-minus-No-AI difference and 95% interval."),
        "",
    ])
    (GENDIR / "table1_baseline_gradient.md").write_text("\n".join(lines), encoding="utf-8")


TABLE2_SPECS = [
    ("Innovation channel", "innovation_count", "Innovation attempts", 1.0, 2, False),
    ("Innovation channel", "innovation_success_count", "Successful innovations", 1.0, 2, False),
    ("Innovation channel", "new_combinations_created", "New knowledge combinations", 1.0, 2, False),
    ("Innovation channel", "niches_discovered", "Niches discovered", 1.0, 2, False),
    ("Innovation channel", "mean_innovation_quality", "Innovation quality†", 1.0, 3, False),
    ("Market channel", "invest_roic", "Investment return per dollar†", 1.0, 3, False),
    ("Market channel", "value_capture_mean", "Value capture†", 1.0, 3, False),
    ("Market channel", "net_worth", "Terminal net worth ($000)", 1e-3, 0, False),
    ("Market channel", "survived", "Five-year survival (pp)", 100.0, 1, True),
]


def build_table_2(ates: pd.DataFrame) -> None:
    rows: list[list[str]] = []
    frontier = ates[ates.tier == "premium"].set_index("outcome")
    current_family = None
    for family, outcome, label, scale, digits, percent_mean in TABLE2_SPECS:
        if family != current_family:
            rows.append([f"*{family}*", "", "", "", ""]); current_family = family
        row = frontier.loc[outcome]
        base = float(row.mean_none) * scale
        effect = float(row.ate_paired) * scale
        lo = effect - 1.96 * float(row.se_paired) * scale
        hi = effect + 1.96 * float(row.se_paired) * scale
        frontier_mean = base + effect
        rows.append([
            label,
            f"{base:.{digits}f}",
            f"{frontier_mean:.{digits}f}",
            fmt_ci(effect, lo, hi, digits=digits, signed=True),
            fmt_p(float(row.p_holm_family)),
        ])
    write_table(
        GENDIR / "table2_channel_effects.md",
        "Table 2. Baseline Frontier effects by outcome channel",
        ["Outcome", "No AI mean", "Frontier mean", "Paired effect [95% CI]", "Holm-adjusted p"],
        rows,
        ("Effects are Frontier minus No AI within the same 50 markets. Holm p-values control family-wise error within "
         "the survival (6 contrasts), economic (30), and innovation (24) outcome families across all three AI tiers. "
         "The survival effect is in percentage points; terminal net worth is in thousands of dollars per founder. "
         "†Conditions on activity in the relevant channel and is descriptive rather than a clean average treatment effect."),
    )


TABLE3_CONDITIONS = [
    ("SHAM_AI_LABELS_FREE", "Labels-only placebo", "Tier label without capability"),
    ("NO_INFORMATION_ADVANTAGE_FREE", "No information advantage", "Human-level information; AI free"),
    ("FREE_AI", "Free AI", "All modeled AI usage charges zero"),
    ("NO_AI_ERRORS", "No hallucination/overconfidence", "Hallucination and overconfidence removed"),
    ("NO_CROWDING", "No crowding", "Competition and convex dilution disabled"),
    ("NO_RETURN_DILUTION", "No return dilution", "Only convex saturation term disabled"),
    ("CAPACITY_AWARE_SELECTION", "Capacity-aware selection", "Full pricing of observed current capacity load"),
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
            if condition == "NO_INFORMATION_ADVANTAGE_FREE" and outcome == "five_year_survival":
                digits = 2
            values.append(fmt_ci(row.mean_effect, row.ci95_low, row.ci95_high, digits=digits, signed=True))
        rows.append([label, manipulation, *values])
    write_table(
        GENDIR / "table3_robustness_boundaries.md",
        "Table 3. Selected rival-explanation, mechanism, and boundary tests",
        ["Condition", "Manipulation", "Δ Net worth ($000)", "Δ combinations", "Δ survival (pp)"],
        rows,
        ("Each cell is the paired Frontier-minus-No-AI mean with a 95% confidence interval over 50 markets. The all-"
         "favorable condition is an intentionally unrealistic sanity check, not a forecast. Strategy and capacity-aware "
         "conditions are responses available at decision time; they do not reveal same-round or future commitments."),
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
    d["se"] = d.survival_delta_sd_pp / np.sqrt(d.n_runs)
    d["p_t"] = 2 * student_t.sf(np.abs(d.survival_delta_pp / d.se), d.n_runs - 1)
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
        ("*Note.* Panel A changes are relative to each tier's canonical baseline. Panel-A p values adjust the 24 "
         "tier-by-dose survival changes. Panel B compares Frontier founders with each condition's declared matched "
         "control and adjusts the seven non-control survival probes. Panel B is exploratory and post hoc. All intervals "
         "use 50 paired markets."),
        "",
    ])
    (GENDIR / "table4_new_probes.md").write_text("\n".join(lines), encoding="utf-8")


def build_table_5(adopt_runs: pd.DataFrame, overall: pd.DataFrame) -> None:
    rows = []
    for condition in ADOPT_CONDITIONS:
        shares = []
        for tier in TIERS:
            shares.append(adopt_runs[(adopt_runs.condition == condition) & (adopt_runs.tier == tier)].tier_share.mean() * 100)
        surv = sample_ci(overall[overall.condition == condition].population_survival, scale=100)
        net = sample_ci(overall[overall.condition == condition].population_net_worth, scale=1e-6)
        rows.append([ADOPT_LABELS[condition], *[f"{v:.1f}" for v in shares], fmt_ci(*surv, 1), fmt_ci(*net, 3)])
    write_table(
        GENDIR / "table5_adoption.md",
        "Table 5. Endogenous adoption outcomes at month 60",
        ["Condition", "No AI (%)", "Basic (%)", "Advanced (%)", "Frontier (%)", "Population survival (%)", "Net worth ($M)"],
        rows,
        ("Tier shares are mean final shares over 50 markets. Population outcomes weight tier-specific means by the "
         "realized share in each market; brackets are 95% confidence intervals across markets. Because founders choose "
         "tiers endogenously, tier-specific outcome differences after sorting are descriptive rather than causal."),
    )


def build_appendix_tables(
    battery: pd.DataFrame,
    outcomes: pd.DataFrame,
    ates: pd.DataFrame,
    capacity: pd.DataFrame,
) -> None:
    full = battery.sort_values("mean_te_pp").copy()
    full.to_csv(GENDIR / "appendix_table_A1_full_robustness.csv", index=False)
    rows = []
    for row in full.itertuples():
        verdict = "Positive" if row.mean_te_pp > 0 else "Negative"
        if not row.holm_significant_05:
            verdict += " (not FWER-significant)"
        digits = 2 if row.condition == "NO_INFORMATION_ADVANTAGE_FREE" else 1
        rows.append([
            row.condition, row.category.replace("_", " "), fmt_ci(row.mean_te_pp, row.ci95_low_pp, row.ci95_high_pp, digits, True),
            fmt_p(row.p_holm_fixed), verdict,
        ])
    write_table(
        GENDIR / "appendix_table_A1_full_robustness.md",
        "Appendix Table A1. Full fixed-tier survival battery",
        ["Condition", "Family", "Frontier − No AI (pp)", f"Holm p ({len(full)})", "Direction / verdict"],
        rows,
        ("Estimates are paired means with 95% confidence intervals over 50 markets, sorted by survival effect and "
         f"Holm-corrected across {len(full)} fixed-tier conditions; emergent-adoption contrasts are excluded. "
         "Raw names are internal identifiers: NO_AI_ERRORS removes "
         "hallucination/overconfidence, not all stochastic error; FRONTIER_REASONING_NO_ERROR is near-error-free; "
         "FRONTIER_PUBLIC_OMNISCIENCE is near-omniscient over public opportunities; and SUBSCRIPTION_ERA restores hybrid "
         "seat fees against the marginal-usage baseline. The all-favorable cell is a reversal check; Table 4 discusses "
         "performativity cells."),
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
        ("λ is penalty strength, γ is the convexity exponent, and κ is the oversubscription threshold. "
         "Each cell contains 50 paired markets. Intervals are mean plus or minus 1.96 standard errors."),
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
                fmt_p(row.p_holm_family),
            ])
    write_table(
        GENDIR / "appendix_table_A3_baseline_ates.md",
        "Appendix Table A3. Full baseline outcome-family estimates",
        ["Outcome", "Tier", "Estimand", "No-AI mean", "Paired effect [95% CI]", "Holm p"],
        ate_rows,
        ("Effects compare each AI tier with No AI within the same 50 markets. Holm adjustment is within the survival, "
         "economic, and innovation families. †Conditional outcomes summarize agents or events observed in the channel "
         "and are descriptive rather than clean average treatment effects."),
    )


def build_appendix_table_a4(ledger_run: pd.DataFrame) -> None:
    """Join the design-invariant P11 choice-set probe to the new ARC ledger."""
    overlap = pd.read_csv(P11 / "choice_set_overlap_summary_p11.csv")
    overlap = overlap.groupby("tier")["jaccard_mean"].mean().reindex(TIERS)
    composition = pd.read_csv(P11 / "choice_set_composition_p11.csv")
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
        ("Opportunity-set overlap is within-tier pairwise Jaccard similarity, and private share is the share of a founder's "
         "visible set discovered privately. Those two diagnostics come from a separate exploratory probe using three seeded "
         "markets, observed at months 15, 30, 45, and 60. The probe is not part of the randomized tier treatment-effect "
         "suite. Top-five fingerprint share is recomputed from the 50 July 20 ARC baseline venture ledgers and groups "
         "matured investments by opportunity fingerprint."),
    )


def write_source_manifest(validation: dict[str, object], exhibit_data: dict[str, object]) -> None:
    files = list(SOURCE_FILES) + sorted((EXPANDED / "venture_panel").glob("BASELINE_run*_ledger.csv"))
    hashes = []
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        hashes.append({
            "path": str(path.relative_to(PROJECT)),
            "bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        })
    payload = {
        "schema_version": 1,
        "package_tag": PACKAGE_TAG,
        "run_tag": RUN_TAG,
        "canonical_commit": "1d8834fefb4f3039d9cfccd3b04d7c84e2d4fe2c",
        "venue": "Entrepreneurship Theory and Practice",
        "medium": "dual-safe color with grayscale-redundant position, shape, and luminance encodings",
        "validation": validation,
        "exhibit_data": exhibit_data,
        "figures": [
            "fig1_baseline_paradox", "fig2_channel_split", "fig3_robustness_boundaries",
            "fig4_adoption_equilibrium", "figA1_created_concentration", "figA2_capacity_grid",
            "figA3_performativity_strategic",
        ],
        "tables": [
            "table1_baseline_gradient", "table2_channel_effects", "table3_robustness_boundaries",
            "table4_new_probes", "table5_adoption", "appendix_table_A1_full_robustness",
            "appendix_table_A2_capacity", "appendix_table_A3_baseline_ates", "appendix_table_A4_choice_sets",
        ],
        "sources": hashes,
    }
    (GENDIR / "results_v11_arc_manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
    adopt_runs, adopt_overall = adoption_run_outcomes()
    adopt_overall.to_csv(GENDIR / "adoption_population_outcomes.csv", index=False)

    main_figure_1(summary, led_summary)
    main_figure_2(ates)
    main_figure_3(battery_for_figure)
    main_figure_4(adopt_runs, adopt_overall)
    appendix_figure_a1(ledger_run)
    appendix_figure_a2(capacity)
    appendix_figure_a3(perf, posthoc)

    build_table_1(summary, fixed_run, ledger_run)
    build_table_2(ates)
    build_table_3(outcome_effects_for_table)
    build_table_4(perf, posthoc)
    build_table_5(adopt_runs, adopt_overall)
    build_appendix_tables(battery, outcome_effects, ates, capacity)
    build_appendix_table_a4(ledger_run)

    grid = capacity[
        capacity["lambda"].isin([1.0, 1.5, 2.0]) & capacity["gamma"].isin([1.0, 1.5, 2.0])
        & capacity["kappa"].isin([1.0, 1.5, 2.0]) & np.isclose(capacity.capacity_scale, 1.0)
        & np.isclose(capacity.capacity_sigma, 1.5) & np.isclose(capacity.action_hhi_blend, 0.0)
        & np.isclose(capacity.decision_crowding_aversion, 0.0)
    ]
    exhibit_data = {
        "fixed_survival_conditions": len(battery),
        "fixed_survival_conditions_negative": int((battery.mean_te_pp < 0).sum()),
        "fixed_survival_conditions_holm_significant": int(battery.holm_significant_05.sum()),
        "fixed_negative_conditions_holm_significant": int(((battery.mean_te_pp < 0) & battery.holm_significant_05).sum()),
        "capacity_grid_cells_negative": int((grid.frontier_effect_pp < 0).sum()),
        "capacity_grid_range_pp": [float(grid.frontier_effect_pp.min()), float(grid.frontier_effect_pp.max())],
    }
    write_source_manifest(validation, exhibit_data)
    print(json.dumps({"validation": validation, "exhibit_data": exhibit_data,
                      "figdir": str(FIGDIR), "gendir": str(GENDIR)}, indent=2))


if __name__ == "__main__":
    main()
