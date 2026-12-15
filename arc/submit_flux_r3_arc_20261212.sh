#!/bin/bash
set -euo pipefail

# Submit the complete Round 3 Flux provenance-linked 5-job ARC package:
#   1. Expanded fixed-tier (87) + adoption/addenda (14) suites @ 50 paired seeds (5,050 runs)
#   2. Capacity-identification pure-I/K sweep (33 cells) @ 50 paired seeds (1,650 runs)
#   3. Strategic post hoc counterfactuals (9 conditions) @ 50 paired seeds (450 runs)
#   4. Round 3 Strategic-Anticipation Tool-Symmetry factorial (33 cells) @ 50 paired seeds (1,650 runs)
#   5. Dependent validation & analysis gate (afterok all 4 compute jobs)
#
# Total: 8,800 simulations (8,800,000 founder histories).
#
# Usage from the ARC glimpse_abm/julia project directory:
#   RUN_TAG=flux_r3_20261212_v1 bash arc/submit_flux_r3_arc_20261212.sh

if ! command -v sbatch >/dev/null 2>&1; then
  echo "FATAL: sbatch is not available. Run this on ARC from the glimpse_abm/julia directory." >&2
  exit 1
fi

required_scripts=(
  arc/job_flux_r3_full_20261212.sh
  arc/job_flux_r3_capacity_20261212.sh
  arc/job_flux_r3_posthoc_20261212.sh
  arc/job_flux_r3_strategic_20261212.sh
  arc/job_flux_r3_postrun_analysis_20261212.sh
  scripts/run_reviewer_robustness_suite.jl
  scripts/run_capacity_identification_sweep.jl
  scripts/run_posthoc_strategic_counterfactuals.jl
  scripts/strategic_anticipation_worker.jl
  scripts/run_strategic_anticipation_suite.py
  scripts/analyze_arc_pure_ik_results.py
  scripts/analyze_performative_market_results.py
  scripts/analyze_posthoc_strategic_results.py
  scripts/analyze_strategic_anticipation_results.py
)
for script in "${required_scripts[@]}"; do
  if [[ ! -f "$script" ]]; then
    echo "FATAL: missing $script. Run from the glimpse_abm/julia project directory." >&2
    exit 1
  fi
done

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  runtime_commit="$(git rev-parse HEAD)"
  if [[ -n "${SUBMISSION_GIT_COMMIT:-}" && "$SUBMISSION_GIT_COMMIT" != "$runtime_commit" ]]; then
    echo "FATAL: SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT does not match checkout $runtime_commit." >&2
    exit 1
  fi
  SUBMISSION_GIT_COMMIT="$runtime_commit"
  dirty_code="$(git status --porcelain -- src scripts test arc Project.toml)"
  if [[ -n "$dirty_code" && "${ALLOW_DIRTY_CODE:-0}" != "1" ]]; then
    echo "FATAL: source/launch tree is dirty; commit or sync it before production submission:" >&2
    echo "$dirty_code" >&2
    echo "Set ALLOW_DIRTY_CODE=1 only for an intentional, recorded non-production probe." >&2
    exit 1
  fi
else
  if [[ -z "${SUBMISSION_GIT_COMMIT:-}" ]]; then
    echo "FATAL: checkout has no Git metadata and SUBMISSION_GIT_COMMIT is unset." >&2
    exit 1
  fi
  if [[ "${ALLOW_DIRTY_CODE:-0}" != "1" ]]; then
    echo "FATAL: production submission requires a Git checkout for clean-tree verification." >&2
    exit 1
  fi
fi

mkdir -p results/arc/logs results

RUN_TAG="${RUN_TAG:-flux_r3_$(date +%Y%m%d_%H%M%S)}"
if [[ ! "$RUN_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "FATAL: RUN_TAG must contain only letters, digits, dot, underscore, and hyphen." >&2
  exit 1
fi
GLIMPSE_ARC_DIR="${GLIMPSE_ARC_DIR:-$(pwd)}"
EXPANDED_DIR="results/reviewer_robustness_flux_r3_${RUN_TAG}"
ADOPTION_DIR="results/reviewer_adoption_flux_r3_${RUN_TAG}"
CAPACITY_DIR="results/capacity_identification_flux_r3_${RUN_TAG}"
POSTHOC_DIR="results/posthoc_strategic_flux_r3_${RUN_TAG}"
STRATEGIC_DIR="results/strategic_anticipation_flux_r3_${RUN_TAG}"
ANALYSIS_DIR="results/flux_r3_arc_analysis_${RUN_TAG}"
SUBMISSION_RECORD="results/arc/flux_r3_submit_${RUN_TAG}.env"

for output_target in \
  "$EXPANDED_DIR" "$ADOPTION_DIR" "$CAPACITY_DIR" "$POSTHOC_DIR" \
  "$STRATEGIC_DIR" "$ANALYSIS_DIR" "$SUBMISSION_RECORD"
do
  if [[ -e "$output_target" ]]; then
    echo "FATAL: output target already exists: $output_target" >&2
    echo "Use a new RUN_TAG; production runners do not resume partial results." >&2
    exit 1
  fi
done

echo "Submitting complete Round 3 Flux ARC 5-job package"
echo "RUN_TAG=$RUN_TAG"
echo "SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT"
echo "GLIMPSE_ARC_DIR=$GLIMPSE_ARC_DIR"

full_submit="$(
  sbatch --parsable \
    --export=ALL,RUN_TAG="$RUN_TAG",GLIMPSE_ARC_DIR="$GLIMPSE_ARC_DIR",SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
    arc/job_flux_r3_full_20261212.sh
)"
FULL_JOB_ID="${full_submit%%;*}"
if [[ -z "$FULL_JOB_ID" || "$FULL_JOB_ID" == *[!0-9]* ]]; then
  echo "FATAL: could not parse full-suite job id from: $full_submit" >&2
  exit 1
fi

capacity_submit="$(
  sbatch --parsable \
    --export=ALL,RUN_TAG="$RUN_TAG",GLIMPSE_ARC_DIR="$GLIMPSE_ARC_DIR",SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
    arc/job_flux_r3_capacity_20261212.sh
)"
CAPACITY_JOB_ID="${capacity_submit%%;*}"
if [[ -z "$CAPACITY_JOB_ID" || "$CAPACITY_JOB_ID" == *[!0-9]* ]]; then
  echo "FATAL: could not parse capacity job id from: $capacity_submit" >&2
  exit 1
fi

posthoc_submit="$(
  sbatch --parsable \
    --export=ALL,RUN_TAG="$RUN_TAG",GLIMPSE_ARC_DIR="$GLIMPSE_ARC_DIR",SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
    arc/job_flux_r3_posthoc_20261212.sh
)"
POSTHOC_JOB_ID="${posthoc_submit%%;*}"
if [[ -z "$POSTHOC_JOB_ID" || "$POSTHOC_JOB_ID" == *[!0-9]* ]]; then
  echo "FATAL: could not parse strategic-posthoc job id from: $posthoc_submit" >&2
  exit 1
fi

strategic_submit="$(
  sbatch --parsable \
    --export=ALL,RUN_TAG="$RUN_TAG",GLIMPSE_ARC_DIR="$GLIMPSE_ARC_DIR",SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
    arc/job_flux_r3_strategic_20261212.sh
)"
STRATEGIC_JOB_ID="${strategic_submit%%;*}"
if [[ -z "$STRATEGIC_JOB_ID" || "$STRATEGIC_JOB_ID" == *[!0-9]* ]]; then
  echo "FATAL: could not parse strategic-anticipation job id from: $strategic_submit" >&2
  exit 1
fi

analysis_submit="$(
  sbatch --parsable \
    --dependency=afterok:${FULL_JOB_ID}:${CAPACITY_JOB_ID}:${POSTHOC_JOB_ID}:${STRATEGIC_JOB_ID} \
    --export=ALL,RUN_TAG="$RUN_TAG",GLIMPSE_ARC_DIR="$GLIMPSE_ARC_DIR",SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
    arc/job_flux_r3_postrun_analysis_20261212.sh
)"
ANALYSIS_JOB_ID="${analysis_submit%%;*}"
if [[ -z "$ANALYSIS_JOB_ID" || "$ANALYSIS_JOB_ID" == *[!0-9]* ]]; then
  echo "FATAL: could not parse post-run-analysis job id from: $analysis_submit" >&2
  exit 1
fi

cat > "$SUBMISSION_RECORD" <<EOF
RUN_TAG=$RUN_TAG
SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT
GLIMPSE_ARC_DIR=$GLIMPSE_ARC_DIR
FULL_JOB_ID=$FULL_JOB_ID
CAPACITY_JOB_ID=$CAPACITY_JOB_ID
POSTHOC_JOB_ID=$POSTHOC_JOB_ID
STRATEGIC_JOB_ID=$STRATEGIC_JOB_ID
ANALYSIS_JOB_ID=$ANALYSIS_JOB_ID
EXPANDED_DIR=$EXPANDED_DIR
ADOPTION_DIR=$ADOPTION_DIR
CAPACITY_DIR=$CAPACITY_DIR
POSTHOC_DIR=$POSTHOC_DIR
STRATEGIC_DIR=$STRATEGIC_DIR
ANALYSIS_DIR=$ANALYSIS_DIR
EOF

echo "Submitted Round 3 Flux ARC jobs:"
echo "  1. full reviewer suite:    $FULL_JOB_ID (87 expanded + 14 adoption @ 50 seeds)"
echo "  2. capacity sweep:         $CAPACITY_JOB_ID (33 cells @ 50 seeds)"
echo "  3. strategic post hoc:     $POSTHOC_JOB_ID (9 conditions @ 50 seeds)"
echo "  4. strategic anticipation: $STRATEGIC_JOB_ID (33 R3 cells @ 50 seeds)"
echo "  5. post-run analysis:      $ANALYSIS_JOB_ID afterok:${FULL_JOB_ID}:${CAPACITY_JOB_ID}:${POSTHOC_JOB_ID}:${STRATEGIC_JOB_ID}"
echo "Submission record: $SUBMISSION_RECORD"
echo "Expected analysis: $ANALYSIS_DIR"
echo "Status: squeue -u \$USER"
