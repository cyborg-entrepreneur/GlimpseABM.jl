#!/bin/bash
#SBATCH --account=entrepreneurship
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=flux_analysis_0720
#SBATCH --output=results/arc/logs/flux_analysis_0720_%j.out
#SBATCH --error=results/arc/logs/flux_analysis_0720_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=dtown@vt.edu

# Dependent post-run gate for the canonical Flux full run. The submit wrapper
# schedules this only after the expanded/adoption, capacity-identification,
# and strategic post hoc jobs all finish successfully.

if [[ -z "${SLURM_JOB_ID:-}" ]] || [[ "$(hostname -s)" == tinkercliffs[12] ]]; then
  echo "FATAL: not inside a SLURM allocation (host=$(hostname -s), SLURM_JOB_ID='${SLURM_JOB_ID:-unset}')." >&2
  echo "       This script must run via sbatch only." >&2
  exit 1
fi

set -euo pipefail
echo "[guard] compute node confirmed: $(hostname -s) (SLURM_JOB_ID=${SLURM_JOB_ID}, CPUs=${SLURM_CPUS_PER_TASK:-?})"
echo "Job $SLURM_JOB_ID started at $(date)"

module reset
module load Julia/1.11.3-linux-x86_64
cd "${GLIMPSE_ARC_DIR:-$HOME/glimpse_abm_robustness}"
mkdir -p results/arc/logs results

RUN_TAG="${RUN_TAG:?RUN_TAG must be exported by the submit wrapper or sbatch --export}"
SUBMISSION_GIT_COMMIT="${SUBMISSION_GIT_COMMIT:?SUBMISSION_GIT_COMMIT must be exported by the submit wrapper}"
EXPANDED_DIR="${EXPANDED_DIR:-results/reviewer_robustness_flux_full_${RUN_TAG}}"
ADOPTION_DIR="${ADOPTION_DIR:-results/reviewer_adoption_flux_full_${RUN_TAG}}"
CAPACITY_DIR="${CAPACITY_DIR:-results/capacity_identification_pure_ik_${RUN_TAG}}"
POSTHOC_DIR="${POSTHOC_DIR:-results/posthoc_strategic_flux_full_${RUN_TAG}}"
ANALYSIS_DIR="${ANALYSIS_DIR:-results/flux_full_arc_analysis_${RUN_TAG}}"
mkdir -p "$ANALYSIS_DIR"

echo "RUN_TAG=$RUN_TAG"
echo "SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT"
echo "EXPANDED_DIR=$EXPANDED_DIR"
echo "ADOPTION_DIR=$ADOPTION_DIR"
echo "CAPACITY_DIR=$CAPACITY_DIR"
echo "POSTHOC_DIR=$POSTHOC_DIR"
echo "ANALYSIS_DIR=$ANALYSIS_DIR"

python3 - <<'PY'
import numpy
import pandas
PY

# Fail closed if any compute job was launched from a different run tag or code
# commit. Keep the audit table even when this gate fails.
python3 - \
  "$RUN_TAG" "$SUBMISSION_GIT_COMMIT" "$ANALYSIS_DIR" \
  "$EXPANDED_DIR" "$ADOPTION_DIR" "$CAPACITY_DIR" "$POSTHOC_DIR" <<'PY'
import csv
import sys
from pathlib import Path

run_tag, expected_commit, analysis_dir, *run_dirs = sys.argv[1:]
labels = ["expanded", "adoption", "capacity", "strategic_posthoc"]
expected_by_suite = {
    "expanded": {
        "script": "run_reviewer_robustness_suite.jl",
        "N_AGENTS": "1000",
        "N_RUNS": "50",
        "N_ROUNDS": "60",
        "BASE_SEED": "20260425",
        "SUITE_PRESET": "expanded",
        "SUITE_SEED_MODE": "paired",
        "VENTURE_PANEL": "true",
    },
    "adoption": {
        "script": "run_reviewer_robustness_suite.jl",
        "N_AGENTS": "1000",
        "N_RUNS": "50",
        "N_ROUNDS": "60",
        "BASE_SEED": "20260425",
        "SUITE_PRESET": "adoption",
        "SUITE_SEED_MODE": "paired",
        "VENTURE_PANEL": "true",
    },
    "capacity": {
        "script": "run_capacity_identification_sweep.jl",
        "N_AGENTS": "1000",
        "N_RUNS": "50",
        "N_ROUNDS": "60",
        "BASE_SEED": "20260425",
    },
    "strategic_posthoc": {
        "script": "run_posthoc_strategic_counterfactuals.jl",
        "N_AGENTS": "1000",
        "N_RUNS": "50",
        "N_ROUNDS": "60",
        "BASE_SEED": "20260425",
    },
}
rows = []
failed = False
for label, raw_dir in zip(labels, run_dirs):
    path = Path(raw_dir) / "run_provenance.csv"
    values = {}
    if path.exists():
        with path.open(newline="") as handle:
            values = {row["parameter"]: row["value"] for row in csv.DictReader(handle)}
    checks = {
        "provenance_file": path.exists(),
        "run_tag": values.get("RUN_TAG") == run_tag,
        "submission_commit": values.get("SUBMISSION_GIT_COMMIT") == expected_commit,
        "runtime_commit": values.get("git_commit") == expected_commit,
        "runtime_code_clean": values.get("git_code_dirty") == "false",
    }
    for parameter, expected_value in expected_by_suite[label].items():
        checks[f"parameter_{parameter}"] = values.get(parameter) == expected_value
    for check, passed in checks.items():
        failed = failed or not passed
        rows.append(
            {
                "suite": label,
                "check": check,
                "status": "pass" if passed else "fail",
                "expected_run_tag": run_tag,
                "observed_run_tag": values.get("RUN_TAG", ""),
                "expected_commit": expected_commit,
                "submission_commit": values.get("SUBMISSION_GIT_COMMIT", ""),
                "runtime_commit": values.get("git_commit", ""),
                "runtime_dirty": values.get("git_dirty", ""),
                "runtime_code_dirty": values.get("git_code_dirty", ""),
                "observed_parameter_value": (
                    values.get(check.removeprefix("parameter_"), "")
                    if check.startswith("parameter_")
                    else ""
                ),
                "provenance_path": str(path),
            }
        )

out = Path(analysis_dir) / "provenance_validation.csv"
with out.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {out}")
if failed:
    raise SystemExit("FATAL: run-tag/code-provenance validation failed")
PY

python3 scripts/analyze_arc_pure_ik_results.py \
  --expanded "$EXPANDED_DIR" \
  --adoption "$ADOPTION_DIR" \
  --capacity "$CAPACITY_DIR" \
  --out "$ANALYSIS_DIR/core" \
  --expected-runs 50 \
  --expected-expanded-conditions 83 \
  --expected-adoption-conditions 14 \
  --n-perm "${N_PERM:-2000}"

python3 scripts/analyze_performative_market_results.py \
  --run "$EXPANDED_DIR" \
  --out "$ANALYSIS_DIR/performativity" \
  --expected-runs 50

python3 scripts/analyze_posthoc_strategic_results.py \
  --run "$POSTHOC_DIR" \
  --out "$ANALYSIS_DIR/strategic_posthoc" \
  --expected-runs 50

cat > "results/arc/flux_analysis_${RUN_TAG}.env" <<EOF
RUN_TAG=$RUN_TAG
SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT
EXPANDED_DIR=$EXPANDED_DIR
ADOPTION_DIR=$ADOPTION_DIR
CAPACITY_DIR=$CAPACITY_DIR
POSTHOC_DIR=$POSTHOC_DIR
ANALYSIS_DIR=$ANALYSIS_DIR
EOF

echo "All post-run validation gates passed."
echo "Job done at $(date)"
