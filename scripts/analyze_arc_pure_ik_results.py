#!/usr/bin/env python3
"""Post-run validation and compact analysis for the pure-I/K ARC rerun.

This script intentionally writes only under a results directory. It does not
write manuscript figures, appendix tables, or draft text.

Usage from glimpse_abm/julia:
  python3 scripts/analyze_arc_pure_ik_results.py \
    --expanded results/reviewer_robustness_pure_ik_canonical_TAG \
    --adoption results/reviewer_adoption_pure_ik_canonical_TAG \
    --capacity results/capacity_identification_pure_ik_TAG \
    --out results/pure_ik_arc_analysis_TAG
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


TIERS = ["none", "basic", "advanced", "premium"]
REQUIRED_REVIEWER_FILES = [
    "run_provenance.csv",
    "reviewer_suite_manifest.csv",
    "reviewer_suite_effective_config.csv",
    "reviewer_suite_per_run.csv",
    "reviewer_suite_summary.csv",
    "reviewer_suite_paired_treatment_effects.csv",
    "reviewer_suite_paired_outcome_effects.csv",
    "reviewer_suite_delta_vs_baseline.csv",
    "reviewer_suite_paradox_scorecard.csv",
]
REQUIRED_CAPACITY_FILES = [
    "run_provenance.csv",
    "capacity_identification_manifest.csv",
    "capacity_identification_raw.csv",
    "capacity_identification_summary.csv",
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def check_files(run_dir: Path, names: list[str], label: str, rows: list[dict]) -> None:
    for name in names:
        path = run_dir / name
        rows.append(
            {
                "check": f"{label}:{name}",
                "status": "pass" if path.exists() else "fail",
                "detail": rel(path),
            }
        )


def expected_seeds(base_seed: int, expected_runs: int) -> list[int]:
    return list(range(base_seed + 1, base_seed + expected_runs + 1))


def check_reviewer_run(
    run_dir: Path,
    label: str,
    expected_runs: int,
    base_seed: int,
    checks: list[dict],
    expected_conditions: int | None = None,
) -> dict:
    check_files(run_dir, REQUIRED_REVIEWER_FILES, label, checks)
    manifest = read_csv(run_dir / "reviewer_suite_manifest.csv")
    if "condition" not in manifest.columns and "name" in manifest.columns:
        manifest = manifest.rename(columns={"name": "condition"})
    per_run = read_csv(run_dir / "reviewer_suite_per_run.csv")
    summary = read_csv(run_dir / "reviewer_suite_summary.csv")
    effects = read_csv(run_dir / "reviewer_suite_paired_treatment_effects.csv")
    config = read_csv(run_dir / "reviewer_suite_effective_config.csv")
    scorecard = read_csv(run_dir / "reviewer_suite_paradox_scorecard.csv")

    manifest_conditions = set(manifest["condition"].astype(str))
    observed_conditions = set(per_run["condition"].astype(str))
    checks.append(
        {
            "check": f"{label}:manifest and per-run condition identities match",
            "status": "pass" if manifest_conditions == observed_conditions else "fail",
            "detail": (
                ""
                if manifest_conditions == observed_conditions
                else (
                    f"missing_from_results={sorted(manifest_conditions - observed_conditions)}; "
                    f"missing_from_manifest={sorted(observed_conditions - manifest_conditions)}"
                )
            ),
        }
    )
    if expected_conditions is not None:
        checks.append(
            {
                "check": f"{label}:expected {expected_conditions} conditions",
                "status": "pass" if len(manifest_conditions) == expected_conditions else "fail",
                "detail": f"n_conditions={len(manifest_conditions)}",
            }
        )

    run_counts = (
        per_run.groupby(["condition", "tier"], observed=True)["seed"]
        .nunique()
        .reset_index(name="n_seeds")
    )
    bad_counts = run_counts[run_counts["n_seeds"] != expected_runs]
    expected_grid_cells = len(manifest_conditions) * len(TIERS)
    checks.append(
        {
            "check": f"{label}:all condition-tier cells have {expected_runs} seeds",
            "status": (
                "pass"
                if len(run_counts) == expected_grid_cells and bad_counts.empty
                else "fail"
            ),
            "detail": (
                f"cells={len(run_counts)}/{expected_grid_cells}"
                if bad_counts.empty
                else (
                    f"cells={len(run_counts)}/{expected_grid_cells}; "
                    f"bad={bad_counts.to_csv(index=False)}"
                )
            ),
        }
    )

    base = per_run[per_run["condition"] == "BASELINE"]
    base_seeds = sorted(base["seed"].dropna().astype(int).unique().tolist())
    checks.append(
        {
            "check": f"{label}:baseline paired seed sequence",
            "status": "pass" if base_seeds == expected_seeds(base_seed, expected_runs) else "fail",
            "detail": f"{base_seeds[:3]} ... {base_seeds[-3:]} ({len(base_seeds)} seeds)",
        }
    )

    baseline_cfg = config[config["condition"] == "BASELINE"]
    if baseline_cfg.empty:
        checks.append({"check": f"{label}:BASELINE effective config present", "status": "fail", "detail": ""})
    else:
        row = baseline_cfg.iloc[0]
        blend = float(row.get("crowding_index_blend", float("nan")))
        checks.append(
            {
                "check": f"{label}:BASELINE pure I/K crowding",
                "status": "pass" if abs(blend) < 1e-12 else "fail",
                "detail": f"crowding_index_blend={blend}",
            }
        )

    action_hhi = config[config["condition"] == "CROWDING_ACTION_HHI_BLEND"]
    if not action_hhi.empty:
        blend = float(action_hhi.iloc[0].get("crowding_index_blend", float("nan")))
        checks.append(
            {
                "check": f"{label}:action-HHI robustness cell uses blend 0.30",
                "status": "pass" if abs(blend - 0.30) < 1e-12 else "fail",
                "detail": f"crowding_index_blend={blend}",
            }
        )

    if "opportunity_stock_flow_residual" in per_run.columns:
        residual = per_run["opportunity_stock_flow_residual"].abs().max()
        checks.append(
            {
                "check": f"{label}:opportunity stock-flow residual",
                "status": "pass" if residual == 0 else "fail",
                "detail": f"max_abs_residual={residual}",
            }
        )

    needed_summary = [
        "mean_capacity_saturation_at_entry",
        "mean_capacity_saturation_at_maturity",
        "mean_effective_capacity_saturation_at_maturity",
        "mean_capacity_saturation_change",
        "mean_post_commitment_rival_capital",
        "mean_post_commitment_rival_capacity_ratio",
        "mean_crowding_return_multiplier",
        "mean_realized_latent_capture",
        "mean_performative_effective_capacity",
        "mean_performative_lagged_commitment",
        "mean_performative_commitment_share",
        "mean_performative_uplift_fraction",
        "exploration_opportunities_created_total_mean",
        "innovation_opportunities_spawned_total_mean",
        "opportunity_stock_flow_residual_mean",
    ]
    missing_summary = [col for col in needed_summary if col not in summary.columns]
    checks.append(
        {
            "check": f"{label}:proximate telemetry columns exported",
            "status": "pass" if not missing_summary else "fail",
            "detail": ",".join(missing_summary),
        }
    )

    return {
        "manifest": manifest,
        "per_run": per_run,
        "summary": summary,
        "effects": effects,
        "config": config,
        "scorecard": scorecard,
    }


def check_capacity_run(
    run_dir: Path,
    expected_runs: int,
    expected_cells: int,
    checks: list[dict],
) -> dict:
    check_files(run_dir, REQUIRED_CAPACITY_FILES, "capacity", checks)
    manifest = read_csv(run_dir / "capacity_identification_manifest.csv")
    raw = read_csv(run_dir / "capacity_identification_raw.csv")
    summary = read_csv(run_dir / "capacity_identification_summary.csv")

    n_cells = manifest["cell"].nunique()
    checks.append(
        {
            "check": f"capacity:expected {expected_cells} cells",
            "status": "pass" if n_cells == expected_cells else "fail",
            "detail": f"n_cells={n_cells}",
        }
    )

    manifest_cells = set(manifest["cell"].unique())
    raw_cells = set(raw["cell"].unique())
    missing_cells = sorted(manifest_cells - raw_cells)
    extra_cells = sorted(raw_cells - manifest_cells)
    counts = raw.groupby("cell", observed=True)["seed"].nunique()
    bad = counts[counts != expected_runs]
    all_ok = (not missing_cells) and (not extra_cells) and (len(counts) == expected_cells) and bad.empty
    detail_parts = []
    if missing_cells:
        detail_parts.append(f"missing={','.join(missing_cells)}")
    if extra_cells:
        detail_parts.append(f"extra={','.join(extra_cells)}")
    if not bad.empty:
        detail_parts.append(bad.to_csv().strip())
    checks.append(
        {
            "check": f"capacity:all {expected_cells} manifest cells present with {expected_runs} seeds",
            "status": "pass" if all_ok else "fail",
            "detail": "; ".join(detail_parts),
        }
    )

    canonical = manifest[manifest["cell"] == "CANONICAL_IK"]
    action = manifest[manifest["cell"] == "CROWDING_ACTION_HHI_BLEND"]
    if canonical.empty:
        checks.append({"check": "capacity:CANONICAL_IK present", "status": "fail", "detail": ""})
    else:
        checks.append(
            {
                "check": "capacity:CANONICAL_IK pure I/K",
                "status": "pass" if float(canonical.iloc[0]["action_hhi_blend"]) == 0.0 else "fail",
                "detail": f"action_hhi_blend={float(canonical.iloc[0]['action_hhi_blend'])}",
            }
        )
    if action.empty:
        checks.append({"check": "capacity:CROWDING_ACTION_HHI_BLEND present", "status": "fail", "detail": ""})
    else:
        checks.append(
            {
                "check": "capacity:action-HHI robustness blend",
                "status": "pass" if abs(float(action.iloc[0]["action_hhi_blend"]) - 0.30) < 1e-12 else "fail",
                "detail": f"action_hhi_blend={float(action.iloc[0]['action_hhi_blend'])}",
            }
        )

    return {"manifest": manifest, "raw": raw, "summary": summary}


def run_ate(expanded: Path, n_perm: int, checks: list[dict]) -> Path:
    cmd = [
        sys.executable,
        "scripts/estimate_outcome_ates.py",
        str(expanded),
        "--condition",
        "BASELINE",
        "--n-perm",
        str(n_perm),
    ]
    result = subprocess.run(cmd, text=True, capture_output=True)
    out = expanded / "ates_BASELINE.csv"
    checks.append(
        {
            "check": "analysis:baseline outcome ATEs",
            "status": "pass" if result.returncode == 0 and out.exists() else "fail",
            "detail": result.stdout[-2000:] if result.returncode == 0 else result.stderr[-4000:],
        }
    )
    return out


def write_outputs(
    out_dir: Path,
    expanded_dir: Path,
    adoption_dir: Path,
    capacity_dir: Path,
    expanded: dict,
    adoption: dict,
    capacity: dict,
    checks: list[dict],
    ate_path: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    fixed_effects = expanded["effects"].copy()
    fixed_effects["source_suite"] = "expanded"
    adoption_effects = adoption["effects"].copy()
    adoption_effects["source_suite"] = "adoption"
    effects = pd.concat([fixed_effects, adoption_effects], ignore_index=True)
    frontier = effects[effects["tier"] == "premium"].copy()
    frontier.to_csv(out_dir / "frontier_effects_all.csv", index=False)

    baseline_chain = expanded["summary"][
        expanded["summary"]["condition"].eq("BASELINE")
    ].copy()
    keep = [
        "condition",
        "tier",
        "tier_label",
        "survival_mean",
        "te_vs_none_pp",
        "matured_investment_count_mean",
        "mean_capacity_saturation_at_entry",
        "mean_capacity_saturation_at_maturity",
        "mean_effective_capacity_saturation_at_maturity",
        "mean_capacity_saturation_change",
        "mean_post_commitment_rival_capacity_ratio",
        "post_commitment_rival_incidence",
        "mean_crowding_return_multiplier",
        "mean_realized_latent_capture",
        "mean_performative_effective_capacity",
        "mean_performative_lagged_commitment",
        "mean_performative_commitment_share",
        "mean_performative_uplift_fraction",
        "exploration_niche_events_total_mean",
        "exploration_opportunities_created_total_mean",
        "innovation_opportunities_spawned_total_mean",
        "opportunity_stock_flow_residual_mean",
    ]
    baseline_chain[[col for col in keep if col in baseline_chain.columns]].to_csv(
        out_dir / "baseline_causal_chain.csv", index=False
    )

    cap_summary = capacity["summary"].copy()
    cap_summary.to_csv(out_dir / "capacity_identification_summary.csv", index=False)
    key_cap = cap_summary[
        cap_summary["cell"].isin(
            [
                "CANONICAL_IK",
                "CROWDING_ACTION_HHI_BLEND",
                "CAPACITY_MEAN_HALF",
                "CAPACITY_MEAN_DOUBLE",
                "CAPACITY_TAIL_TRUNCATED",
                "CAPACITY_TAIL_MODERATE",
                "CAPACITY_AWARE_SELECTION",
            ]
        )
    ].copy()
    key_cap.to_csv(out_dir / "capacity_identification_key_cells.csv", index=False)

    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(out_dir / "validation_checks.csv", index=False)

    base_frontier = frontier[
        (frontier["condition"] == "BASELINE") & (frontier["source_suite"] == "expanded")
    ]
    base_te = float(base_frontier["mean_te_pp"].iloc[0]) if not base_frontier.empty else float("nan")
    action_blend = key_cap[key_cap["cell"] == "CROWDING_ACTION_HHI_BLEND"]
    canonical = key_cap[key_cap["cell"] == "CANONICAL_IK"]
    cap_aware = key_cap[key_cap["cell"] == "CAPACITY_AWARE_SELECTION"]

    lines = [
        "# Pure I/K ARC Rerun Analysis",
        "",
        "## Sources",
        "",
        f"- Expanded suite: `{rel(expanded_dir)}`",
        f"- Adoption suite: `{rel(adoption_dir)}`",
        f"- Capacity-identification sweep: `{rel(capacity_dir)}`",
        f"- Baseline outcome ATE file: `{rel(ate_path)}`",
        "",
        "## Validation",
        "",
    ]
    for _, row in checks_df.iterrows():
        lines.append(f"- {row['status'].upper()}: {row['check']} ({row['detail']})")

    lines.extend(
        [
            "",
            "## Key Results",
            "",
            f"- Expanded-suite BASELINE frontier survival effect: {base_te:+.2f} pp.",
        ]
    )
    if not canonical.empty:
        lines.append(
            "- Capacity sweep CANONICAL_IK frontier effect: "
            f"{float(canonical['frontier_effect_pp'].iloc[0]):+.2f} pp; "
            f"mean multiplier {float(canonical['mean_crowding_multiplier'].iloc[0]):.3f}."
        )
    if not action_blend.empty:
        lines.append(
            "- Capacity sweep CROWDING_ACTION_HHI_BLEND frontier effect: "
            f"{float(action_blend['frontier_effect_pp'].iloc[0]):+.2f} pp."
        )
    if not cap_aware.empty:
        lines.append(
            "- Capacity-aware selection boundary frontier effect: "
            f"{float(cap_aware['frontier_effect_pp'].iloc[0]):+.2f} pp."
        )
    lines.extend(
        [
            "",
            "## Output Tables",
            "",
            "- `frontier_effects_all.csv`",
            "- `baseline_causal_chain.csv`",
            "- `capacity_identification_summary.csv`",
            "- `capacity_identification_key_cells.csv`",
            "- `validation_checks.csv`",
            "",
            "No manuscript files were written by this analysis script.",
            "",
        ]
    )
    (out_dir / "arc_pure_ik_analysis_report.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--expanded", required=True, type=Path)
    ap.add_argument("--adoption", required=True, type=Path)
    ap.add_argument("--capacity", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--expected-runs", default=50, type=int)
    ap.add_argument("--expected-capacity-runs", default=None, type=int)
    ap.add_argument("--expected-capacity-cells", default=33, type=int)
    ap.add_argument("--expected-expanded-conditions", default=None, type=int)
    ap.add_argument("--expected-adoption-conditions", default=None, type=int)
    ap.add_argument("--base-seed", default=20260425, type=int)
    ap.add_argument("--n-perm", default=2000, type=int)
    args = ap.parse_args()

    checks: list[dict] = []
    expected_capacity_runs = args.expected_capacity_runs or args.expected_runs
    expanded = check_reviewer_run(
        args.expanded,
        "expanded",
        args.expected_runs,
        args.base_seed,
        checks,
        args.expected_expanded_conditions,
    )
    adoption = check_reviewer_run(
        args.adoption,
        "adoption",
        args.expected_runs,
        args.base_seed,
        checks,
        args.expected_adoption_conditions,
    )
    capacity = check_capacity_run(
        args.capacity,
        expected_capacity_runs,
        args.expected_capacity_cells,
        checks,
    )
    ate_path = run_ate(args.expanded, args.n_perm, checks)
    write_outputs(
        args.out,
        args.expanded,
        args.adoption,
        args.capacity,
        expanded,
        adoption,
        capacity,
        checks,
        ate_path,
    )

    failed = [row for row in checks if row["status"] == "fail"]
    print(f"Wrote analysis outputs to {args.out}")
    if failed:
        print("FAILED CHECKS:")
        for row in failed:
            print(f"  - {row['check']}: {row['detail']}")
        sys.exit(1)
    print("All validation checks passed.")


if __name__ == "__main__":
    main()
