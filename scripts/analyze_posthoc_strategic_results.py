#!/usr/bin/env python3
"""Validate and summarize the strategic post hoc ARC counterfactuals."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd


BASELINE = "POSTHOC_BASELINE"
SEQUENTIAL = "SEQUENTIAL_SIGNAL_BASELINE"
CONDITIONS = [
    BASELINE,
    SEQUENTIAL,
    "WEAK_TARGETING_LOW",
    "WEAK_TARGETING_HIGH",
    "STRONG_TARGETING_PLACEBO",
    "WEAK_AGENT_TARGETING_ENDOGENOUS",
    "MANIPULATION_AMPLIFY",
    "MANIPULATION_DECOY",
    "WEAK_TARGETING_PLUS_DECOY",
]
MANIPULATION = {
    "MANIPULATION_AMPLIFY",
    "MANIPULATION_DECOY",
    "WEAK_TARGETING_PLUS_DECOY",
}
MULTIPLIER_TREATMENTS = {
    "WEAK_TARGETING_LOW",
    "WEAK_TARGETING_HIGH",
    "STRONG_TARGETING_PLACEBO",
    "WEAK_TARGETING_PLUS_DECOY",
}
REQUIRED_FILES = [
    "run_provenance.csv",
    "posthoc_condition_manifest.csv",
    "posthoc_agent_outcomes.csv",
    "posthoc_investment_events.csv",
    "posthoc_per_run_summary.csv",
    "posthoc_paired_effects.csv",
    "posthoc_paradox_tier_summary.csv",
    "posthoc_premium_none_paradox_deltas.csv",
    "posthoc_premium_none_paradox_delta_summary.csv",
]


def reference_for(condition: str) -> str:
    return SEQUENTIAL if condition in MANIPULATION else BASELINE


def add_check(checks: list[dict], name: str, passed: bool, detail: str = "") -> None:
    checks.append({"check": name, "status": "pass" if passed else "fail", "detail": detail})


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes", "on"})


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def require_columns(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
    checks: list[dict],
) -> bool:
    missing = sorted(set(columns) - set(frame.columns))
    add_check(checks, f"{label}:required columns", not missing, ",".join(missing))
    return not missing


def liveness_panel(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (condition, tier), group in events.groupby(["condition", "tier"], observed=True):
        multiplier = numeric(group["posthoc_weak_targeting_multiplier"])
        signals_added = numeric(group["posthoc_manipulation_signals_added"]).fillna(0.0)
        signal_on_choice = numeric(
            group["posthoc_manipulation_signal_count_on_choice"]
        ).fillna(0.0)
        targeted = as_bool(group["posthoc_weak_agent_targeting_applied"])
        late = group["sequential_decision_role"].astype(str).eq("late")
        rows.append(
            {
                "condition": str(condition),
                "tier": str(tier),
                "n_investment_events": len(group),
                "mean_targeting_multiplier": float(multiplier.mean()),
                "max_targeting_multiplier": float(multiplier.max()),
                "weak_agent_targeting_rate": float(targeted.mean()),
                "manipulation_signals_added": float(signals_added.sum()),
                "late_investment_events": int(late.sum()),
                "late_events_exposed_to_manipulation": int(
                    ((signal_on_choice > 0.0) & late).sum()
                ),
                "manipulation_choice_exposure_rate": (
                    float(((signal_on_choice > 0.0) & late).sum() / late.sum())
                    if late.any()
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    out_dir: Path,
    run_dir: Path,
    checks: list[dict],
    effects: pd.DataFrame,
) -> None:
    pd.DataFrame(checks).to_csv(
        out_dir / "posthoc_strategic_validation_checks.csv", index=False
    )
    lines = [
        "# Strategic Post Hoc ARC Analysis",
        "",
        f"Source: `{run_dir}`",
        "",
        "## Validation",
        "",
    ]
    for row in checks:
        suffix = f" ({row['detail']})" if row["detail"] else ""
        lines.append(f"- {row['status'].upper()}: {row['check']}{suffix}")

    lines.extend(["", "## Frontier treatment effects", ""])
    required = {"condition", "tier", "survival_delta_pp", "mean_final_capital_delta"}
    if required.issubset(effects.columns):
        frontier = effects[effects["tier"].eq("premium")]
        for condition in CONDITIONS[1:]:
            row = frontier[frontier["condition"].eq(condition)]
            if row.empty:
                lines.append(f"- `{condition}`: estimate unavailable.")
                continue
            result = row.iloc[0]
            lines.append(
                f"- `{condition}` vs `{result['reference_condition']}`: "
                f"survival {float(result['survival_delta_pp']):+.2f} pp; "
                f"mean terminal capital {float(result['mean_final_capital_delta']):+,.0f}."
            )
    else:
        lines.append("- Paired-effect table unavailable or structurally incomplete.")

    lines.extend(
        [
            "",
            "## Output tables",
            "",
            "- `posthoc_frontier_paired_effects.csv`",
            "- `posthoc_mechanism_liveness.csv`",
            "- `posthoc_paradox_delta_summary.csv`",
            "- `posthoc_strategic_validation_checks.csv`",
            "",
            "No manuscript files were written.",
            "",
        ]
    )
    (out_dir / "POSTHOC_STRATEGIC_ARC_REPORT.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-runs", default=50, type=int)
    parser.add_argument("--base-seed", default=20260425, type=int)
    parser.add_argument(
        "--skip-liveness",
        action="store_true",
        help="Skip nonzero-exposure checks for tiny local smoke runs.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    missing_files = [name for name in REQUIRED_FILES if not (args.run / name).exists()]
    add_check(checks, "required strategic post hoc artifacts", not missing_files, ",".join(missing_files))
    if missing_files:
        write_report(args.out, args.run, checks, pd.DataFrame())
        raise SystemExit(1)

    manifest = pd.read_csv(args.run / "posthoc_condition_manifest.csv")
    agents = pd.read_csv(args.run / "posthoc_agent_outcomes.csv")
    events = pd.read_csv(args.run / "posthoc_investment_events.csv")
    per_run = pd.read_csv(args.run / "posthoc_per_run_summary.csv")
    effects = pd.read_csv(args.run / "posthoc_paired_effects.csv")
    paradox_summary = pd.read_csv(
        args.run / "posthoc_premium_none_paradox_delta_summary.csv"
    )

    structural_ok = all(
        [
            require_columns(
                manifest,
                ["condition", "family", "reference_condition"],
                "manifest",
                checks,
            ),
            require_columns(
                agents,
                ["condition", "run_idx", "seed", "tier", "agent_id"],
                "agent outcomes",
                checks,
            ),
            require_columns(
                events,
                [
                    "condition",
                    "run_idx",
                    "seed",
                    "tier",
                    "posthoc_weak_targeting_multiplier",
                    "posthoc_weak_agent_targeting_applied",
                    "posthoc_manipulation_signals_added",
                    "posthoc_manipulation_signal_count_on_choice",
                    "sequential_decision_role",
                ],
                "investment events",
                checks,
            ),
            require_columns(
                per_run,
                ["condition", "run_idx", "seed", "tier"],
                "per-run summary",
                checks,
            ),
            require_columns(
                effects,
                [
                    "condition",
                    "reference_condition",
                    "tier",
                    "n_runs",
                    "survival_delta_pp",
                    "mean_final_capital_delta",
                ],
                "paired effects",
                checks,
            ),
        ]
    )
    if not structural_ok:
        write_report(args.out, args.run, checks, effects)
        raise SystemExit(1)

    manifest_conditions = set(manifest["condition"].astype(str))
    add_check(
        checks,
        "all strategic post hoc conditions are present",
        set(CONDITIONS) == manifest_conditions,
        f"missing={sorted(set(CONDITIONS) - manifest_conditions)}; extra={sorted(manifest_conditions - set(CONDITIONS))}",
    )
    reference_errors = []
    for condition in CONDITIONS:
        rows = manifest[manifest["condition"].eq(condition)]
        expected = reference_for(condition)
        if len(rows) != 1 or str(rows.iloc[0]["reference_condition"]) != expected:
            reference_errors.append(condition)
    add_check(checks, "condition manifests declare the correct matched controls", not reference_errors, ",".join(reference_errors))

    counts = (
        per_run.groupby(["condition", "tier"], observed=True)["seed"]
        .nunique()
        .reset_index(name="n_seeds")
    )
    bad_counts = counts[counts["n_seeds"].ne(args.expected_runs)]
    add_check(
        checks,
        f"all condition-tier cells have {args.expected_runs} seeds",
        len(counts) == len(CONDITIONS) * 4 and bad_counts.empty,
        f"cells={len(counts)}/{len(CONDITIONS) * 4}; bad={len(bad_counts)}",
    )
    expected_seeds = list(range(args.base_seed + 1, args.base_seed + args.expected_runs + 1))
    seed_errors = []
    for condition in CONDITIONS:
        observed = sorted(
            per_run[per_run["condition"].eq(condition)]["seed"]
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        if observed != expected_seeds:
            seed_errors.append(condition)
    add_check(checks, "all conditions use the canonical paired seed sequence", not seed_errors, ",".join(seed_errors))

    effect_errors = []
    expected_effect_rows = (len(CONDITIONS) - 1) * 4
    for _, row in effects.iterrows():
        condition = str(row["condition"])
        if str(row["reference_condition"]) != reference_for(condition):
            effect_errors.append(f"{condition}:reference")
        if int(row["n_runs"]) != args.expected_runs:
            effect_errors.append(f"{condition}:{row['tier']}:n={row['n_runs']}")
    add_check(
        checks,
        "paired-effect panel is complete and uses matched controls",
        len(effects) == expected_effect_rows and not effect_errors,
        f"rows={len(effects)}/{expected_effect_rows}; errors={';'.join(effect_errors)}",
    )

    panel = liveness_panel(events)
    if args.skip_liveness:
        add_check(checks, "mechanism liveness checks", True, "skipped by --skip-liveness")
    else:
        liveness_errors = []
        for condition in MULTIPLIER_TREATMENTS:
            subset = panel[
                panel["condition"].eq(condition) & panel["tier"].eq("premium")
            ]
            if subset.empty or float(subset.iloc[0]["max_targeting_multiplier"]) <= 1.0:
                liveness_errors.append(f"{condition}:targeting_multiplier")
        weak_agent = panel[
            panel["condition"].eq("WEAK_AGENT_TARGETING_ENDOGENOUS")
            & panel["tier"].eq("premium")
        ]
        if weak_agent.empty or float(weak_agent.iloc[0]["weak_agent_targeting_rate"]) <= 0.0:
            liveness_errors.append("WEAK_AGENT_TARGETING_ENDOGENOUS:targeting_rate")
        for condition in MANIPULATION:
            subset = panel[panel["condition"].eq(condition)]
            if subset.empty or float(subset["manipulation_signals_added"].sum()) <= 0.0:
                liveness_errors.append(f"{condition}:signals_added")
            if subset.empty or int(subset["late_events_exposed_to_manipulation"].sum()) <= 0:
                liveness_errors.append(f"{condition}:choice_exposure")
        sequential = panel[panel["condition"].eq(SEQUENTIAL)]
        if sequential.empty or int(sequential["late_investment_events"].sum()) <= 0:
            liveness_errors.append("SEQUENTIAL_SIGNAL_BASELINE:no_late_events")
        if not sequential.empty and float(sequential["manipulation_signals_added"].sum()) != 0.0:
            liveness_errors.append("SEQUENTIAL_SIGNAL_BASELINE:treatment_signal_leak")
        add_check(
            checks,
            "all strategic mechanisms fire and reach their choice consumers",
            not liveness_errors,
            ",".join(liveness_errors),
        )

    frontier = effects[effects["tier"].eq("premium")].copy()
    frontier.to_csv(args.out / "posthoc_frontier_paired_effects.csv", index=False)
    panel.to_csv(args.out / "posthoc_mechanism_liveness.csv", index=False)
    paradox_summary.to_csv(args.out / "posthoc_paradox_delta_summary.csv", index=False)
    write_report(args.out, args.run, checks, effects)

    failed = [row for row in checks if row["status"] == "fail"]
    print(f"Wrote strategic post hoc analysis to {args.out}")
    if failed:
        print("FAILED CHECKS:", file=sys.stderr)
        for row in failed:
            print(f"  - {row['check']}: {row['detail']}", file=sys.stderr)
        raise SystemExit(1)
    print("All strategic post hoc validation checks passed.")


if __name__ == "__main__":
    main()
