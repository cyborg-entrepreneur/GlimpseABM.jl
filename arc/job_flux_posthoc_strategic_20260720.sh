#!/bin/bash
#SBATCH --account=entrepreneurship
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --job-name=flux_posthoc_0720
#SBATCH --output=results/arc/logs/flux_posthoc_0720_%j.out
#SBATCH --error=results/arc/logs/flux_posthoc_0720_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=dtown@vt.edu

# Nine strategic post hoc conditions x 50 paired seeds = 450 simulations.
# Manipulation cells are paired to the sequential-protocol control; all other
# treatments are paired to the ordinary post hoc baseline by construction.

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
POSTHOC_DIR="results/posthoc_strategic_flux_full_${RUN_TAG}"

echo "RUN_TAG=$RUN_TAG"
echo "SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT"
echo "POSTHOC_DIR=$POSTHOC_DIR"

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

DRY_RUN=1 julia --project=. scripts/run_posthoc_strategic_counterfactuals.jl
julia --project=. test/test_posthoc_strategic_counterfactuals.jl

N_AGENTS=1000 N_RUNS=50 N_ROUNDS=60 \
  BASE_SEED=20260425 \
  RUN_TAG="$RUN_TAG" SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
  OUT_DIR="$POSTHOC_DIR" \
  julia -t 64 --project=. scripts/run_posthoc_strategic_counterfactuals.jl

cat > "results/arc/flux_posthoc_${RUN_TAG}.env" <<EOF
RUN_TAG=$RUN_TAG
SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT
POSTHOC_DIR=$POSTHOC_DIR
EOF

echo "Job done at $(date)"
