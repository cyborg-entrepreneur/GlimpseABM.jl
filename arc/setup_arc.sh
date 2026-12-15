#!/bin/bash
# ============================================================
# ARC Setup Script — GlimpseABM
#
# Run this ONCE after uploading the project to ARC.
# Sets up Julia environment and installs dependencies.
#
# Usage:
#   ssh tinkercliffs1.arc.vt.edu
#   cd /home/$USER/glimpse_abm_robustness
#   bash arc/setup_arc.sh
# ============================================================

echo "=== Setting up GlimpseABM on ARC ==="

# Pkg.instantiate + Pkg.precompile take 5-10 minutes and peg a CPU.
# That's a login-node abuse pattern (https://docs.arc.vt.edu/usage/abuse.html),
# so we route the Julia install through srun onto a compute node. The login
# node only loads the module list; the heavy work happens on the allocated node.

module reset
module load Julia/1.11.3-linux-x86_64
echo "Julia version (login node, header check): $(julia --version)"

echo "Installing Julia dependencies on a compute node via srun..."
srun --account=entrepreneurship \
     --partition=normal_q \
     --nodes=1 --ntasks=1 --cpus-per-task=4 \
     --mem=8G --time=00:30:00 \
     --job-name=glimpse-pkg-setup \
     bash -c '
        # HARD COMPUTE-NODE GUARD: abort if this somehow runs outside srun.
        if [ -z "${SLURM_JOB_ID:-}" ] || [ "$(hostname -s)" = tinkercliffs1 ] || [ "$(hostname -s)" = tinkercliffs2 ]; then
          echo "FATAL: not on a compute node (host=$(hostname -s)) - refusing precompile." >&2; exit 1
        fi
        echo "[guard] compute node confirmed: $(hostname -s) (SLURM_JOB_ID=$SLURM_JOB_ID)"
        module reset
        module load Julia/1.11.3-linux-x86_64
        if ! grep -q "julia_version = \"1.11.3\"" Manifest.toml 2>/dev/null; then
          echo "Regenerating Manifest.toml for ARC Julia/1.11.3"
          rm -f Manifest.toml
        fi
        julia --project=. -e "
            using Pkg
            Pkg.instantiate()
            Pkg.precompile()
            println(\"Dependencies installed successfully.\")
        "
    '

# Create output directories
mkdir -p results/arc
mkdir -p results/arc/logs

echo ""
echo "=== Setup complete ==="
echo "Submit jobs with:"
echo "  RUN_TAG=flux_full_20260720_v1 bash arc/submit_flux_full_arc_20260720.sh"
echo "This submits the expanded/adoption suites, capacity-identification sweep,"
echo "strategic post hoc suite, and dependent validation/analysis job."
echo "Check status with: squeue -u \$USER"
