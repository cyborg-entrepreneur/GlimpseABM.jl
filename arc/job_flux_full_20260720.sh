#!/bin/bash
#SBATCH --account=entrepreneurship
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=flux_full_0720
#SBATCH --output=results/arc/logs/flux_full_0720_%j.out
#SBATCH --error=results/arc/logs/flux_full_0720_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=dtown@vt.edu

# Canonical Flux full run prepared 2026-07-20.
#
# At this code state the bundle is 83 expanded fixed-tier conditions plus 14
# adoption/addendum conditions, each at 50 paired seeds: 4,850 simulations.
# The six performed-demand cells live in the expanded suite and therefore share
# the canonical baseline, seed schedule, venture-panel schema, and provenance.

if [[ -z "${SLURM_JOB_ID:-}" ]] || [[ "$(hostname -s)" == tinkercliffs[12] ]]; then
  echo "FATAL: not inside a SLURM allocation (host=$(hostname -s), SLURM_JOB_ID='${SLURM_JOB_ID:-unset}')." >&2
  echo "       This script does heavy compute and must run via sbatch only." >&2
  exit 1
fi

set -euo pipefail
echo "[guard] compute node confirmed: $(hostname -s) (SLURM_JOB_ID=${SLURM_JOB_ID}, CPUs=${SLURM_CPUS_PER_TASK:-?})"
echo "Job $SLURM_JOB_ID started at $(date)"

module reset
module load Julia/1.11.3-linux-x86_64
cd "${GLIMPSE_ARC_DIR:-$HOME/glimpse_abm_robustness}"
mkdir -p results/arc/logs results

RUN_TAG="${RUN_TAG:-20260720_${SLURM_JOB_ID}}"
SUBMISSION_GIT_COMMIT="${SUBMISSION_GIT_COMMIT:-unknown}"
EXPANDED_DIR="results/reviewer_robustness_flux_full_${RUN_TAG}"
ADOPTION_DIR="results/reviewer_adoption_flux_full_${RUN_TAG}"

echo "RUN_TAG=$RUN_TAG"
echo "SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT"
echo "EXPANDED_DIR=$EXPANDED_DIR"
echo "ADOPTION_DIR=$ADOPTION_DIR"

ensure_arc_julia_env() {
  local lockdir="results/arc/pkg_setup.lock"
  echo "Acquiring Julia package setup lock: $lockdir"
  while ! mkdir "$lockdir" 2>/dev/null; do
    echo "Package setup lock is held by another job; waiting 15 seconds..."
    sleep 15
  done
  cleanup_pkg_lock() {
    rmdir "$lockdir" 2>/dev/null || true
  }
  trap cleanup_pkg_lock EXIT

  if ! grep -q 'julia_version = "1.11.3"' Manifest.toml 2>/dev/null; then
    echo "Regenerating Manifest.toml for ARC Julia/1.11.3"
    rm -f Manifest.toml
  fi
  julia -t auto --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

  cleanup_pkg_lock
  trap - EXIT
}

ensure_arc_julia_env

# ARC-side production-path preflight. These commands are intentionally much
# smaller than Pkg.test while exercising the new performative lifecycle,
# summary/export contract, and action-dictionary consistency.
SUITE_PRESET=expanded DRY_RUN=1 julia --project=. scripts/run_reviewer_robustness_suite.jl
SUITE_PRESET=adoption DRY_RUN=1 julia --project=. scripts/run_reviewer_robustness_suite.jl
julia --project=. test/test_action_keys.jl
julia --project=. test/test_robustness_suite_wiring.jl
julia --project=. test/test_crowding_convexity.jl
julia --project=. test/test_diagnostics.jl

SUITE_PRESET=expanded \
  N_AGENTS=1000 N_RUNS=50 N_ROUNDS=60 \
  BASE_SEED=20260425 SUITE_SEED_MODE=paired VENTURE_PANEL=1 \
  RUN_TAG="$RUN_TAG" SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
  OUTPUT_DIR="$EXPANDED_DIR" \
  julia -t 64 --project=. scripts/run_reviewer_robustness_suite.jl

SUITE_PRESET=adoption \
  N_AGENTS=1000 N_RUNS=50 N_ROUNDS=60 \
  BASE_SEED=20260425 SUITE_SEED_MODE=paired VENTURE_PANEL=1 \
  RUN_TAG="$RUN_TAG" SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
  OUTPUT_DIR="$ADOPTION_DIR" \
  julia -t 64 --project=. scripts/run_reviewer_robustness_suite.jl

cat > "results/arc/flux_full_${RUN_TAG}.env" <<EOF
RUN_TAG=$RUN_TAG
SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT
EXPANDED_DIR=$EXPANDED_DIR
ADOPTION_DIR=$ADOPTION_DIR
EOF

echo "Job done at $(date)"
