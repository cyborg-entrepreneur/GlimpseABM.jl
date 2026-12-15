#!/usr/bin/env python3
"""Validate and summarize the performed-demand ARC counterfactuals.

This analysis reads one expanded reviewer-suite result directory. It writes a
focused post hoc package under ``--out`` and never modifies manuscript files.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd


TIERS = ["none", "basic", "advanced", "premium"]
BASELINE = "BASELINE"
PERFORMATIVE = {
    "PERFORMATIVE_COMMON_025": ("common", 0.25, False),
    "PERFORMATIVE_COMMON_050": ("common", 0.50, False),
    "PERFORMATIVE_COMMON_100": ("common", 1.00, False),
    "PERFORMATIVE_APPROPRIABLE_025": ("appropriable", 0.25, True),
    "PERFORMATIVE_APPROPRIABLE_050": ("appropriable", 0.50, True),
    "PERFORMATIVE_APPROPRIABLE_100": ("appropriable", 1.00, True),
}
SELECTED = [BASELINE, *PERFORMATIVE]
REQUIRED_FILES = [
    "run_provenance.csv",
    "reviewer_suite_manifest.csv",
    "reviewer_suite_effective_config.csv",
    "reviewer_suite_per_run.csv",
    "reviewer_suite_summary.csv",
    "reviewer_suite_paired_outcome_effects.csv",
]
TELEMETRY = [
    "mean_capacity_saturation_at_maturity",
    "mean_effective_capacity_saturation_at_maturity",
    "mean_crowding_return_multiplier",
    "mean_realized_latent_capture",
    "mean_performative_effective_capacity",
    "mean_performative_lagged_commitment",
    "mean_performative_commitment_share",
    "mean_performative_uplift_fraction",
]
DELTA_SPECS = [
    ("survival_rate", "five_year_survival", "survival", 100.0, "percentage_points"),
    ("mean_net_worth", "terminal_net_worth", "economic", 1.0e-3, "thousand_usd_per_founder"),
    ("combinations_per_agent", "knowledge_combinations", "innovation", 1.0, "combinations_per_founder"),
    ("mean_effective_capacity_saturation_at_maturity", "effective_capacity_load", "mechanism", 1.0, "ratio"),
    ("mean_crowding_return_multiplier", "crowding_return_multiplier", "mechanism", 1.0, "multiple"),
    ("mean_realized_latent_capture", "realized_latent_capture", "mechanism", 1.0, "ratio"),
    ("mean_performative_effective_capacity", "effective_capacity", "performative_dose", 1.0e-6, "million_usd"),
    ("mean_performative_uplift_fraction", "performed_demand_uplift", "performative_dose", 100.0, "percentage_points"),
]


def add_check(checks: list[dict], name: str, passed: bool, detail: str = "") -> None:
    checks.append({"check": name, "status": "pass" if passed else "fail", "detail": detail})


def finite(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values[values.notna() & values.map(math.isfinite)]


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def require_columns(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
    checks: list[dict],
) -> bool:
    missing = sorted(set(columns) - set(frame.columns))
    add_check(checks, f"{label}:required columns", not missing, ",".join(missing))
    return not missing


def normalize_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    """Use the analysis-facing condition key across historical manifest schemas."""
    if "condition" not in frame.columns and "name" in frame.columns:
        return frame.rename(columns={"name": "condition"})
    return frame


def paired_deltas(per_run: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    baseline = per_run[per_run["condition"].eq(BASELINE)]
    for condition, (mode, elasticity, appropriable) in PERFORMATIVE.items():
        treatment = per_run[per_run["condition"].eq(condition)]
        for tier in TIERS:
            treatment_tier = treatment[treatment["tier"].eq(tier)]
            baseline_tier = baseline[baseline["tier"].eq(tier)]
            for source, outcome, family, scale, unit in DELTA_SPECS:
                merged = treatment_tier[["run_idx", "seed", source]].merge(
                    baseline_tier[["run_idx", "seed", source]],
                    on=["run_idx", "seed"],
                    how="inner",
                    suffixes=("_treatment", "_baseline"),
                )
                tcol = f"{source}_treatment"
                bcol = f"{source}_baseline"
                merged[tcol] = pd.to_numeric(merged[tcol], errors="coerce")
                merged[bcol] = pd.to_numeric(merged[bcol], errors="coerce")
                merged = merged[
                    merged[tcol].notna()
                    & merged[bcol].notna()
                    & merged[tcol].map(math.isfinite)
                    & merged[bcol].map(math.isfinite)
                ]
                if merged.empty:
                    continue
                delta = (merged[tcol] - merged[bcol]) * scale
                n = len(delta)
                mean_delta = float(delta.mean())
                sd_delta = float(delta.std(ddof=1)) if n > 1 else 0.0
                se_delta = sd_delta / math.sqrt(n)
                rows.append(
                    {
                        "condition": condition,
                        "mode": mode,
                        "elasticity": elasticity,
                        "appropriable": appropriable,
                        "tier": tier,
                        "outcome": outcome,
                        "outcome_family": family,
                        "source_column": source,
                        "unit": unit,
                        "n_paired_runs": n,
                        "treatment_mean": float(merged[tcol].mean()) * scale,
                        "baseline_mean": float(merged[bcol].mean()) * scale,
                        "mean_delta_vs_baseline": mean_delta,
                        "sd_delta": sd_delta,
                        "se_delta": se_delta,
                        "ci95_low": mean_delta - 1.96 * se_delta,
                        "ci95_high": mean_delta + 1.96 * se_delta,
                    }
                )
    return pd.DataFrame(rows)


def write_report(
    out_dir: Path,
    run_dir: Path,
    checks: list[dict],
    paired_outcomes: pd.DataFrame,
    deltas: pd.DataFrame,
) -> None:
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(out_dir / "performative_validation_checks.csv", index=False)
    lines = [
        "# Performative-Market Post Hoc Analysis",
        "",
        f"Source: `{run_dir}`",
        "",
        "## Validation",
        "",
    ]
    for row in checks:
        suffix = f" ({row['detail']})" if row["detail"] else ""
        lines.append(f"- {row['status'].upper()}: {row['check']}{suffix}")

    lines.extend(["", "## Frontier results", ""])
    has_outcomes = {"condition", "tier", "outcome", "mean_effect"}.issubset(
        paired_outcomes.columns
    )
    has_deltas = {
        "condition",
        "tier",
        "outcome",
        "mean_delta_vs_baseline",
    }.issubset(deltas.columns)
    for condition in PERFORMATIVE:
        survival = (
            paired_outcomes[
                paired_outcomes["condition"].eq(condition)
                & paired_outcomes["tier"].eq("premium")
                & paired_outcomes["outcome"].eq("five_year_survival")
            ]
            if has_outcomes
            else pd.DataFrame()
        )
        baseline_delta = (
            deltas[
                deltas["condition"].eq(condition)
                & deltas["tier"].eq("premium")
                & deltas["outcome"].eq("five_year_survival")
            ]
            if has_deltas
            else pd.DataFrame()
        )
        if survival.empty:
            lines.append(f"- `{condition}`: survival estimate unavailable.")
            continue
        estimate = float(survival.iloc[0]["mean_effect"])
        delta = (
            float(baseline_delta.iloc[0]["mean_delta_vs_baseline"])
            if not baseline_delta.empty
            else float("nan")
        )
        lines.append(
            f"- `{condition}`: Frontier-minus-No-AI survival = {estimate:+.2f} pp; "
            f"change from canonical baseline = {delta:+.2f} pp."
        )

    lines.extend(
        [
            "",
            "## Output tables",
            "",
            "- `performative_condition_config.csv`",
            "- `performative_tier_summary.csv`",
            "- `performative_paired_outcomes.csv`",
            "- `performative_vs_baseline_paired_deltas.csv`",
            "- `performative_validation_checks.csv`",
            "",
            "No manuscript files were written.",
            "",
        ]
    )
    (out_dir / "PERFORMATIVE_MARKET_REPORT.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-runs", default=50, type=int)
    parser.add_argument("--base-seed", default=20260425, type=int)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    missing_files = [name for name in REQUIRED_FILES if not (args.run / name).exists()]
    add_check(checks, "required expanded-suite artifacts", not missing_files, ",".join(missing_files))
    if missing_files:
        write_report(args.out, args.run, checks, pd.DataFrame(), pd.DataFrame())
        print(f"Missing required files: {', '.join(missing_files)}", file=sys.stderr)
        raise SystemExit(1)

    manifest = normalize_manifest(
        pd.read_csv(args.run / "reviewer_suite_manifest.csv")
    )
    config = pd.read_csv(args.run / "reviewer_suite_effective_config.csv")
    per_run = pd.read_csv(args.run / "reviewer_suite_per_run.csv")
    summary = pd.read_csv(args.run / "reviewer_suite_summary.csv")
    paired_outcomes = pd.read_csv(args.run / "reviewer_suite_paired_outcome_effects.csv")

    structural_ok = all(
        [
            require_columns(manifest, ["condition"], "manifest", checks),
            require_columns(
                config,
                [
                    "condition",
                    "performative_demand_elasticity",
                    "performative_demand_appropriable",
                ],
                "effective config",
                checks,
            ),
            require_columns(
                per_run,
                [
                    "condition",
                    "tier",
                    "run_idx",
                    "seed",
                    "survival_rate",
                    "mean_net_worth",
                    "combinations_per_agent",
                    *TELEMETRY,
                ],
                "per-run",
                checks,
            ),
            require_columns(
                summary,
                ["condition", "tier", *TELEMETRY],
                "summary",
                checks,
            ),
            require_columns(
                paired_outcomes,
                ["condition", "tier", "outcome", "n_runs", "mean_effect"],
                "paired outcomes",
                checks,
            ),
        ]
    )
    if not structural_ok:
        write_report(args.out, args.run, checks, pd.DataFrame(), pd.DataFrame())
        raise SystemExit(1)

    manifest_conditions = set(manifest["condition"].astype(str))
    add_check(
        checks,
        "all performed-demand conditions are in the run manifest",
        set(SELECTED).issubset(manifest_conditions),
        ",".join(sorted(set(SELECTED) - manifest_conditions)),
    )

    config_rows = config[config["condition"].isin(SELECTED)].copy()
    config_errors: list[str] = []
    for condition in SELECTED:
        rows = config_rows[config_rows["condition"].eq(condition)]
        if len(rows) != 1:
            config_errors.append(f"{condition}:rows={len(rows)}")
            continue
        expected_mode, expected_elasticity, expected_appropriable = (
            ("baseline", 0.0, False)
            if condition == BASELINE
            else PERFORMATIVE[condition]
        )
        row = rows.iloc[0]
        actual_elasticity = float(row["performative_demand_elasticity"])
        actual_appropriable = as_bool(row["performative_demand_appropriable"])
        if abs(actual_elasticity - expected_elasticity) > 1.0e-12:
            config_errors.append(
                f"{condition}:elasticity={actual_elasticity} expected={expected_elasticity}"
            )
        if actual_appropriable != expected_appropriable:
            config_errors.append(
                f"{condition}:appropriable={actual_appropriable} expected={expected_appropriable}"
            )
        config_rows.loc[config_rows["condition"].eq(condition), "performative_mode"] = expected_mode
    add_check(checks, "performed-demand effective configs match labels", not config_errors, "; ".join(config_errors))

    selected_run = per_run[per_run["condition"].isin(SELECTED)].copy()
    counts = (
        selected_run.groupby(["condition", "tier"], observed=True)["seed"]
        .nunique()
        .reset_index(name="n_seeds")
    )
    expected_cells = len(SELECTED) * len(TIERS)
    bad_counts = counts[counts["n_seeds"].ne(args.expected_runs)]
    complete_grid = len(counts) == expected_cells and bad_counts.empty
    add_check(
        checks,
        f"performed-demand condition-tier cells have {args.expected_runs} paired seeds",
        complete_grid,
        f"cells={len(counts)}/{expected_cells}; bad={len(bad_counts)}",
    )
    expected_seeds = list(range(args.base_seed + 1, args.base_seed + args.expected_runs + 1))
    seed_errors = []
    for condition in SELECTED:
        observed = sorted(
            selected_run[selected_run["condition"].eq(condition)]["seed"]
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        if observed != expected_seeds:
            seed_errors.append(condition)
    add_check(checks, "performed-demand cells use the canonical paired seed sequence", not seed_errors, ",".join(seed_errors))

    baseline_uplift = finite(
        selected_run[selected_run["condition"].eq(BASELINE)][
            "mean_performative_uplift_fraction"
        ]
    )
    add_check(
        checks,
        "baseline performed-demand uplift is exactly zero",
        not baseline_uplift.empty and float(baseline_uplift.abs().max()) <= 1.0e-12,
        f"max_abs={float(baseline_uplift.abs().max()) if not baseline_uplift.empty else 'missing'}",
    )

    liveness_errors = []
    for condition in PERFORMATIVE:
        values = finite(
            selected_run[selected_run["condition"].eq(condition)][
                "mean_performative_uplift_fraction"
            ]
        )
        if values.empty or not (values > 0.0).any():
            liveness_errors.append(condition)
    add_check(checks, "every performed-demand treatment delivers positive dose", not liveness_errors, ",".join(liveness_errors))

    common = selected_run[selected_run["condition"].str.startswith("PERFORMATIVE_COMMON_")]
    common_share = finite(common["mean_performative_commitment_share"])
    add_check(
        checks,
        "common-good treatment uses unit commitment share",
        not common_share.empty and float((common_share - 1.0).abs().max()) <= 1.0e-12,
        f"max_abs_error={float((common_share - 1.0).abs().max()) if not common_share.empty else 'missing'}",
    )
    appropriable = selected_run[
        selected_run["condition"].str.startswith("PERFORMATIVE_APPROPRIABLE_")
    ]
    appropriable_share = finite(appropriable["mean_performative_commitment_share"])
    bounded = (
        not appropriable_share.empty
        and appropriable_share.between(0.0, 1.0).all()
        and (appropriable_share < 1.0 - 1.0e-12).any()
    )
    add_check(
        checks,
        "appropriable treatment uses a live founder-level share in [0,1]",
        bounded,
        (
            f"range=[{float(appropriable_share.min()):.6g},"
            f"{float(appropriable_share.max()):.6g}]"
            if not appropriable_share.empty
            else "missing"
        ),
    )

    treatment_rows = selected_run[selected_run["condition"].ne(BASELINE)]
    raw_load = pd.to_numeric(
        treatment_rows["mean_capacity_saturation_at_maturity"], errors="coerce"
    )
    effective_load = pd.to_numeric(
        treatment_rows["mean_effective_capacity_saturation_at_maturity"], errors="coerce"
    )
    comparable = raw_load.notna() & effective_load.notna()
    load_ok = comparable.any() and (
        effective_load[comparable] <= raw_load[comparable] + 1.0e-12
    ).all()
    add_check(
        checks,
        "performed demand weakly lowers effective capacity load",
        bool(load_ok),
        f"comparable_rows={int(comparable.sum())}",
    )

    selected_outcomes = paired_outcomes[
        paired_outcomes["condition"].isin(SELECTED)
    ].copy()
    outcome_counts = selected_outcomes[
        selected_outcomes["tier"].isin(["basic", "advanced", "premium"])
    ]
    bad_outcomes = outcome_counts[
        pd.to_numeric(outcome_counts["n_runs"], errors="coerce").ne(args.expected_runs)
    ]
    expected_outcome_rows = len(SELECTED) * 3 * 3
    add_check(
        checks,
        "paired economic/innovation/survival outcome panel is complete",
        len(outcome_counts) == expected_outcome_rows and bad_outcomes.empty,
        f"rows={len(outcome_counts)}/{expected_outcome_rows}; bad={len(bad_outcomes)}",
    )

    deltas = paired_deltas(selected_run)
    expected_delta_rows = len(PERFORMATIVE) * len(TIERS) * len(DELTA_SPECS)
    add_check(
        checks,
        "condition-vs-baseline paired delta panel is complete",
        len(deltas) == expected_delta_rows
        and deltas["n_paired_runs"].eq(args.expected_runs).all(),
        f"rows={len(deltas)}/{expected_delta_rows}",
    )

    config_rows.to_csv(args.out / "performative_condition_config.csv", index=False)
    summary[summary["condition"].isin(SELECTED)].to_csv(
        args.out / "performative_tier_summary.csv", index=False
    )
    selected_outcomes.to_csv(args.out / "performative_paired_outcomes.csv", index=False)
    deltas.to_csv(args.out / "performative_vs_baseline_paired_deltas.csv", index=False)
    write_report(args.out, args.run, checks, selected_outcomes, deltas)

    failed = [row for row in checks if row["status"] == "fail"]
    print(f"Wrote performed-demand analysis to {args.out}")
    if failed:
        print("FAILED CHECKS:", file=sys.stderr)
        for row in failed:
            print(f"  - {row['check']}: {row['detail']}", file=sys.stderr)
        raise SystemExit(1)
    print("All performed-demand validation checks passed.")


if __name__ == "__main__":
    main()
