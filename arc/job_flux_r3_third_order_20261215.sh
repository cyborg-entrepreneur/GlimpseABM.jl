#!/bin/bash
#SBATCH --account=entrepreneurship
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --job-name=flux_r3_gps3
#SBATCH --output=results/arc/logs/flux_r3_gps3_%j.out
#SBATCH --error=results/arc/logs/flux_r3_gps3_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=dtown@vt.edu

# Core Suite #6: Three-Level GPS Strategic Diffusion, Exogenous Frontier Adoption-Share
# (2%..50%), and Endogenous Strategic Adoption Sweep on the frozen canonical engine (82ac982).
# 23 conditions (19 new unique + 4 ARC-verified 25% anchors) x 50 paired seeds x N=1,000 x 60 rounds
# = 1,150 paired markets (950 new unique markets / 950,000 new founder histories).

if [[ -z "${SLURM_JOB_ID:-}" ]] || [[ "$(hostname -s)" == tinkercliffs[12] ]]; then
  echo "FATAL: not inside a SLURM allocation (host=$(hostname -s), SLURM_JOB_ID='${SLURM_JOB_ID:-unset}')." >&2
  echo "       Run via sbatch on ARC, or run scripts/run_third_order_share_sweep.py locally." >&2
  exit 1
fi

set -euo pipefail
echo "[guard] compute node confirmed: $(hostname -s) (SLURM_JOB_ID=${SLURM_JOB_ID}, CPUs=${SLURM_CPUS_PER_TASK:-?})"
echo "Job $SLURM_JOB_ID started at $(date)"

module reset
module load Julia/1.11.3-linux-x86_64
cd "${GLIMPSE_ARC_DIR:-$HOME/glimpse_abm_robustness}"
mkdir -p results/arc/logs results

RUN_TAG="${RUN_TAG:-flux_r3_20261213_v2}"
OUT_DIR="results/third_order_gps_flux_r3_${RUN_TAG}"

DRY_RUN=1 python3 scripts/run_third_order_share_sweep.py
julia --project=. test/test_tool_symmetry_strategic.jl
julia --project=. test/test_fixed_tier_remediation.jl

RUN_TAG="$RUN_TAG" SWEEP_N_RUNS=50 SWEEP_WORKERS=32 HEAP_SIZE_HINT=2800M \
  SWEEP_OUT_DIR="$OUT_DIR" \
  python3 scripts/run_third_order_share_sweep.py

echo "Job done at $(date)"
