#!/usr/bin/env python3
"""Post hoc diagnostic for weak-founder targeting in the baseline ledger."""

from __future__ import annotations

import argparse
import glob
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


JULIA_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER_DIR = (
    JULIA_DIR
    / "results"
    / "reviewer_robustness_20260701_210049"
    / "venture_panel"
)
TIERS = ["none", "basic", "advanced", "premium"]
WEAK_TIERS = {"none", "basic"}


def opportunity_key(capacity: float, latent: float) -> str:
    return f"{capacity:.12g}|{latent:.12g}"


def load_ledgers(ledger_dir: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(ledger_dir / "BASELINE_run*_ledger.csv")))
    if not files:
        raise FileNotFoundError(f"No BASELINE ledger files found under {ledger_dir}")
    frames = [pd.read_csv(path) for path in files]
    led = pd.concat(frames, ignore_index=True)
    required = {"run_idx", "round", "tier", "amount", "capacity", "latent"}
    missing = required - set(led.columns)
    if missing:
        raise ValueError(f"Ledger is missing required columns: {sorted(missing)}")
    led = led[(led["amount"] > 0) & (led["capacity"] > 0) & (led["latent"] > 0)].copy()
    led["tier"] = led["tier"].astype(str)
    led["opp_key"] = [
        opportunity_key(c, l) for c, l in zip(led["capacity"], led["latent"])
    ]
    return led


def attach_prior_exposure(led: pd.DataFrame) -> pd.DataFrame:
    work = led.copy()
    work["weak_amount"] = np.where(work["tier"].isin(WEAK_TIERS), work["amount"], 0.0)
    work["none_amount"] = np.where(work["tier"] == "none", work["amount"], 0.0)
    work["weak_entry"] = work["tier"].isin(WEAK_TIERS).astype(float)
    by_round = (
        work.groupby(["run_idx", "opp_key", "round"], as_index=False)
        .agg(
            round_total_amount=("amount", "sum"),
            round_weak_amount=("weak_amount", "sum"),
            round_none_amount=("none_amount", "sum"),
            round_weak_entries=("weak_entry", "sum"),
            capacity=("capacity", "first"),
            latent=("latent", "first"),
        )
        .sort_values(["run_idx", "opp_key", "round"])
    )

    grouped = by_round.groupby(["run_idx", "opp_key"], sort=False)
    by_round["prior_total_amount"] = grouped["round_total_amount"].cumsum() - by_round["round_total_amount"]
    by_round["prior_weak_amount"] = grouped["round_weak_amount"].cumsum() - by_round["round_weak_amount"]
    by_round["prior_none_amount"] = grouped["round_none_amount"].cumsum() - by_round["round_none_amount"]
    by_round["prior_weak_entries"] = grouped["round_weak_entries"].cumsum() - by_round["round_weak_entries"]

    prior_cols = [
        "run_idx",
        "opp_key",
        "round",
        "prior_total_amount",
        "prior_weak_amount",
        "prior_none_amount",
        "prior_weak_entries",
    ]
    work = work.merge(by_round[prior_cols], on=["run_idx", "opp_key", "round"], how="left")
    for col in prior_cols[3:]:
        work[col] = work[col].fillna(0.0)

    work["prior_weak_occupied"] = work["prior_weak_amount"] > 0
    work["prior_none_occupied"] = work["prior_none_amount"] > 0
    work["prior_weak_share"] = np.where(
        work["prior_total_amount"] > 0,
        work["prior_weak_amount"] / work["prior_total_amount"],
        0.0,
    )
    work["prior_none_share"] = np.where(
        work["prior_total_amount"] > 0,
        work["prior_none_amount"] / work["prior_total_amount"],
        0.0,
    )
    work["prior_weak_saturation"] = 1.0 - np.exp(
        -work["prior_weak_amount"] / work["capacity"].clip(lower=1.0)
    )
    work["prior_weak_exposure"] = (
        work["prior_weak_share"] * work["prior_weak_saturation"]
    )
    return work


def summarize_by_tier(work: pd.DataFrame) -> pd.DataFrame:
    summary = (
        work.groupby("tier", observed=True)
        .agg(
            n_investments=("amount", "size"),
            prior_weak_entry_share=("prior_weak_occupied", "mean"),
            prior_none_entry_share=("prior_none_occupied", "mean"),
            prior_weak_share=("prior_weak_share", "mean"),
            prior_none_share=("prior_none_share", "mean"),
            prior_weak_exposure=("prior_weak_exposure", "mean"),
            mean_latent=("latent", "mean"),
            mean_capacity=("capacity", "mean"),
            mean_round=("round", "mean"),
        )
        .reindex(TIERS)
        .reset_index()
    )
    pct_cols = [
        "prior_weak_entry_share",
        "prior_none_entry_share",
        "prior_weak_share",
        "prior_none_share",
        "prior_weak_exposure",
    ]
    for col in pct_cols:
        summary[col] *= 100.0
    return summary


def per_run_contrast(work: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run_idx, d in work.groupby("run_idx"):
        premium = d[d["tier"] == "premium"]
        others = d[d["tier"] != "premium"]
        if premium.empty or others.empty:
            continue
        rows.append(
            {
                "run_idx": run_idx,
                "premium_minus_other_weak_entry_share_pp": 100.0
                * (premium["prior_weak_occupied"].mean() - others["prior_weak_occupied"].mean()),
                "premium_minus_other_weak_exposure_pp": 100.0
                * (premium["prior_weak_exposure"].mean() - others["prior_weak_exposure"].mean()),
                "premium_prior_weak_entry_share_pct": 100.0
                * premium["prior_weak_occupied"].mean(),
                "other_prior_weak_entry_share_pct": 100.0
                * others["prior_weak_occupied"].mean(),
            }
        )
    return pd.DataFrame(rows)


def stratified_contrast(work: pd.DataFrame) -> pd.DataFrame:
    d = work.copy()
    d["latent_bin"] = pd.qcut(d["latent"], 10, duplicates="drop")
    d["capacity_bin"] = pd.qcut(d["capacity"], 10, duplicates="drop")
    d["round_bin"] = pd.cut(d["round"], bins=[0, 15, 30, 45, 60, 10_000], include_lowest=True)
    rows = []
    for keys, cell in d.groupby(["latent_bin", "capacity_bin", "round_bin"], observed=True):
        premium = cell[cell["tier"] == "premium"]
        others = cell[cell["tier"] != "premium"]
        if len(premium) < 5 or len(others) < 5:
            continue
        rows.append(
            {
                "latent_bin": str(keys[0]),
                "capacity_bin": str(keys[1]),
                "round_bin": str(keys[2]),
                "n_premium": len(premium),
                "n_other": len(others),
                "weak_exposure_delta_pp": 100.0
                * (premium["prior_weak_exposure"].mean() - others["prior_weak_exposure"].mean()),
                "weak_entry_delta_pp": 100.0
                * (premium["prior_weak_occupied"].mean() - others["prior_weak_occupied"].mean()),
            }
        )
    cells = pd.DataFrame(rows)
    if cells.empty:
        return cells
    weight = cells["n_premium"] / cells["n_premium"].sum()
    weighted = pd.DataFrame(
        [
            {
                "latent_bin": "(weighted)",
                "capacity_bin": "(weighted)",
                "round_bin": "(all)",
                "n_premium": cells["n_premium"].sum(),
                "n_other": cells["n_other"].sum(),
                "weak_exposure_delta_pp": float((cells["weak_exposure_delta_pp"] * weight).sum()),
                "weak_entry_delta_pp": float((cells["weak_entry_delta_pp"] * weight).sum()),
            }
        ]
    )
    return pd.concat([weighted, cells], ignore_index=True)


def bootstrap_summary(per_run: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = [
        "premium_minus_other_weak_entry_share_pp",
        "premium_minus_other_weak_exposure_pp",
    ]
    rows = []
    n = len(per_run)
    for col in cols:
        values = per_run[col].to_numpy(dtype=float)
        draws = np.empty(n_boot)
        for i in range(n_boot):
            draws[i] = rng.choice(values, size=n, replace=True).mean()
        rows.append(
            {
                "metric": col,
                "mean": values.mean(),
                "ci95_low": np.quantile(draws, 0.025),
                "ci95_high": np.quantile(draws, 0.975),
                "n_runs": n,
            }
        )
    return pd.DataFrame(rows)


def write_note(out_dir: Path, summary: pd.DataFrame, boot: pd.DataFrame, strat: pd.DataFrame) -> None:
    prem = summary[summary["tier"] == "premium"].iloc[0]
    weak_entry = boot[boot["metric"] == "premium_minus_other_weak_entry_share_pp"].iloc[0]
    weak_exp = boot[boot["metric"] == "premium_minus_other_weak_exposure_pp"].iloc[0]
    strat_head = ""
    if not strat.empty:
        row = strat.iloc[0]
        strat_head = (
            f"\nValue/capacity/round-stratified weighted contrast: "
            f"weak-entry delta {row['weak_entry_delta_pp']:.2f} pp; "
            f"weak-exposure delta {row['weak_exposure_delta_pp']:.2f} pp.\n"
        )
    note = f"""# Post Hoc Weak-Targeting Diagnostic

This diagnostic uses the primary baseline venture ledger only. It asks whether
Frontier investments are disproportionately made into opportunity fingerprints
that had prior no-AI/basic capital before the focal investment round.

Frontier prior weak-entry share: {prem['prior_weak_entry_share']:.2f}%.

Premium-minus-other weak-entry contrast: {weak_entry['mean']:.2f} pp
[{weak_entry['ci95_low']:.2f}, {weak_entry['ci95_high']:.2f}].

Premium-minus-other weak-exposure contrast: {weak_exp['mean']:.2f} pp
[{weak_exp['ci95_low']:.2f}, {weak_exp['ci95_high']:.2f}].
{strat_head}
Interpretation discipline: this is an observational ledger diagnostic, not a
claim about intent. It can support discussion of whether the primary baseline
already resembles weak-founder targeting, and it provides a baseline for the
explicit post hoc counterfactual simulations.
"""
    (out_dir / "POSTHOC_WEAK_TARGETING_NOTE.md").write_text(note)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-dir", type=Path, default=DEFAULT_LEDGER_DIR)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=JULIA_DIR
        / "results"
        / f"posthoc_weak_targeting_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260702)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    led = load_ledgers(args.ledger_dir)
    work = attach_prior_exposure(led)
    summary = summarize_by_tier(work)
    per_run = per_run_contrast(work)
    strat = stratified_contrast(work)
    boot = bootstrap_summary(per_run, max(100, args.bootstrap), args.seed)

    work_sample_cols = [
        "condition",
        "run_idx",
        "round",
        "agent_id",
        "tier",
        "amount",
        "capacity",
        "latent",
        "prior_weak_occupied",
        "prior_weak_share",
        "prior_weak_exposure",
    ]
    summary.to_csv(args.out_dir / "weak_targeting_tier_summary.csv", index=False)
    per_run.to_csv(args.out_dir / "weak_targeting_per_run_contrasts.csv", index=False)
    strat.to_csv(args.out_dir / "weak_targeting_stratified_contrasts.csv", index=False)
    boot.to_csv(args.out_dir / "weak_targeting_bootstrap_summary.csv", index=False)
    work[work_sample_cols].to_csv(args.out_dir / "weak_targeting_investment_panel.csv", index=False)
    write_note(args.out_dir, summary, boot, strat)
    print(f"Wrote post hoc weak-targeting outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
