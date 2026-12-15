#!/bin/bash
set -euo pipefail

# Submit one provenance-linked Flux production package:
#   1. expanded fixed-tier + adoption/addendum suites
#   2. capacity-identification sweep
#   3. strategic post hoc counterfactuals
#   4. validation/analysis after all three compute jobs succeed
#
# Usage from the ARC Julia project directory:
#   RUN_TAG=flux_full_20260720_v1 bash arc/submit_flux_full_arc_20260720.sh

if ! command -v sbatch >/dev/null 2>&1; then
  echo "FATAL: sbatch is not available. Run this on ARC from the project directory." >&2
  exit 1
fi

required_scripts=(
  arc/job_flux_full_20260720.sh
  arc/job_capacity_identification_20260710.sh
  arc/job_flux_posthoc_strategic_20260720.sh
  arc/job_flux_postrun_analysis_20260720.sh
  scripts/run_reviewer_robustness_suite.jl
  scripts/run_capacity_identification_sweep.jl
  scripts/run_posthoc_strategic_counterfactuals.jl
  scripts/analyze_arc_pure_ik_results.py
  scripts/analyze_performative_market_results.py
  scripts/analyze_posthoc_strategic_results.py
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

RUN_TAG="${RUN_TAG:-flux_full_$(date +%Y%m%d_%H%M%S)}"
if [[ ! "$RUN_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "FATAL: RUN_TAG must contain only letters, digits, dot, underscore, and hyphen." >&2
  exit 1
fi
GLIMPSE_ARC_DIR="${GLIMPSE_ARC_DIR:-$(pwd)}"
EXPANDED_DIR="results/reviewer_robustness_flux_full_${RUN_TAG}"
ADOPTION_DIR="results/reviewer_adoption_flux_full_${RUN_TAG}"
CAPACITY_DIR="results/capacity_identification_pure_ik_${RUN_TAG}"
POSTHOC_DIR="results/posthoc_strategic_flux_full_${RUN_TAG}"
ANALYSIS_DIR="results/flux_full_arc_analysis_${RUN_TAG}"
SUBMISSION_RECORD="results/arc/flux_submit_${RUN_TAG}.env"

for output_target in \
  "$EXPANDED_DIR" "$ADOPTION_DIR" "$CAPACITY_DIR" "$POSTHOC_DIR" \
  "$ANALYSIS_DIR" "$SUBMISSION_RECORD"
do
  if [[ -e "$output_target" ]]; then
    echo "FATAL: output target already exists: $output_target" >&2
    echo "Use a new RUN_TAG; production runners do not resume partial results." >&2
    exit 1
  fi
done

echo "Submitting complete Flux ARC package"
echo "RUN_TAG=$RUN_TAG"
echo "SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT"
echo "GLIMPSE_ARC_DIR=$GLIMPSE_ARC_DIR"

full_submit="$(
  sbatch --parsable \
    --export=ALL,RUN_TAG="$RUN_TAG",GLIMPSE_ARC_DIR="$GLIMPSE_ARC_DIR",SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
    arc/job_flux_full_20260720.sh
)"
FULL_JOB_ID="${full_submit%%;*}"
if [[ -z "$FULL_JOB_ID" || "$FULL_JOB_ID" == *[!0-9]* ]]; then
  echo "FATAL: could not parse full-suite job id from: $full_submit" >&2
  exit 1
fi

capacity_submit="$(
  sbatch --parsable \
    --export=ALL,RUN_TAG="$RUN_TAG",GLIMPSE_ARC_DIR="$GLIMPSE_ARC_DIR",SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
    arc/job_capacity_identification_20260710.sh
)"
CAPACITY_JOB_ID="${capacity_submit%%;*}"
if [[ -z "$CAPACITY_JOB_ID" || "$CAPACITY_JOB_ID" == *[!0-9]* ]]; then
  echo "FATAL: could not parse capacity job id from: $capacity_submit" >&2
  exit 1
fi

posthoc_submit="$(
  sbatch --parsable \
    --export=ALL,RUN_TAG="$RUN_TAG",GLIMPSE_ARC_DIR="$GLIMPSE_ARC_DIR",SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
    arc/job_flux_posthoc_strategic_20260720.sh
)"
POSTHOC_JOB_ID="${posthoc_submit%%;*}"
if [[ -z "$POSTHOC_JOB_ID" || "$POSTHOC_JOB_ID" == *[!0-9]* ]]; then
  echo "FATAL: could not parse strategic-posthoc job id from: $posthoc_submit" >&2
  exit 1
fi

analysis_submit="$(
  sbatch --parsable \
    --dependency=afterok:${FULL_JOB_ID}:${CAPACITY_JOB_ID}:${POSTHOC_JOB_ID} \
    --export=ALL,RUN_TAG="$RUN_TAG",GLIMPSE_ARC_DIR="$GLIMPSE_ARC_DIR",SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
    arc/job_flux_postrun_analysis_20260720.sh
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
ANALYSIS_JOB_ID=$ANALYSIS_JOB_ID
EXPANDED_DIR=$EXPANDED_DIR
ADOPTION_DIR=$ADOPTION_DIR
CAPACITY_DIR=$CAPACITY_DIR
POSTHOC_DIR=$POSTHOC_DIR
ANALYSIS_DIR=$ANALYSIS_DIR
EOF

echo "Submitted jobs:"
echo "  full suite:         $FULL_JOB_ID"
echo "  capacity sweep:     $CAPACITY_JOB_ID"
echo "  strategic post hoc: $POSTHOC_JOB_ID"
echo "  post-run analysis:  $ANALYSIS_JOB_ID afterok:$FULL_JOB_ID:$CAPACITY_JOB_ID:$POSTHOC_JOB_ID"
echo "Expected analysis: $ANALYSIS_DIR"
echo "Status: squeue -u \$USER"
