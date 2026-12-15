#!/bin/bash
#SBATCH --account=entrepreneurship
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --job-name=flux_r3_strat
#SBATCH --output=results/arc/logs/flux_r3_strat_%j.out
#SBATCH --error=results/arc/logs/flux_r3_strat_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=dtown@vt.edu

# Round 3 Strategic-Anticipation Tool-Symmetry Factorial (remediated engine
# with observable private reach and tier-accurate lagged coverage).
# 33 conditions (24 realistic tier-neutral burn + 9 baseline burn continuity)
# x 50 paired seeds x N=1000 x 60 rounds = 1,650 simulations (1.65M founders).
#
# Uses 32 persistent single-threaded Julia processes (zero shared-GC contention,
# bounded heap per worker) coordinated over stdin/stdout pipes.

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

RUN_TAG="${RUN_TAG:-flux_r3_${SLURM_JOB_ID}}"
SUBMISSION_GIT_COMMIT="${SUBMISSION_GIT_COMMIT:-unknown}"
STRATEGIC_DIR="results/strategic_anticipation_flux_r3_${RUN_TAG}"

echo "RUN_TAG=$RUN_TAG"
echo "SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT"
echo "STRATEGIC_DIR=$STRATEGIC_DIR"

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

# Preflight: dry-run all 33 configs + strategic & remediation unit tests
DRY_RUN=1 python3 scripts/run_strategic_anticipation_suite.py
julia --project=. test/test_tool_symmetry_strategic.jl
julia --project=. test/test_fixed_tier_remediation.jl

N_AGENTS=1000 N_RUNS=50 N_ROUNDS=60 \
  BASE_SEED=20260425 N_WORKERS=32 HEAP_SIZE_HINT=2800M \
  RUN_TAG="$RUN_TAG" SUBMISSION_GIT_COMMIT="$SUBMISSION_GIT_COMMIT" \
  OUTPUT_DIR="$STRATEGIC_DIR" \
  python3 scripts/run_strategic_anticipation_suite.py

cat > "results/arc/flux_r3_strategic_${RUN_TAG}.env" <<EOF
RUN_TAG=$RUN_TAG
SUBMISSION_GIT_COMMIT=$SUBMISSION_GIT_COMMIT
STRATEGIC_DIR=$STRATEGIC_DIR
EOF

echo "Job done at $(date)"
