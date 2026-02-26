#!/bin/bash
# Generic Slurm job script for INR-Robustness experiments.
# Called by lib.sh/_sbatch_all (via submit / submit_direct) with:
#   --job-name=e{EXP}_{NAME}
#   --chdir=<project root>
#   --export=ALL,DONE_MARKER=<path>,EXP=<N>,NAME=<name>
#
# Partition notes (available: dgx2, gpu, sail):
#   dgx2  : eecs account, 7-day max, 8 GPU-days budget, 1500 GB RAM
#   gpu   : eecs account, 7-day max, 8 GPU-days budget
#   sail  : sail account, best-effort queue
#
# Resource budget per job (1 GPU × 2 days = 2 GPU-days):
#   dgx2/gpu : up to 4 simultaneous 1-GPU/2-day jobs before hitting budget
#   RAM      : 64 GB × 2 days = 128 GB-days per job (well within budget)

#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
#SBATCH --account=eecs
#SBATCH --partition=dgx2,gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00

set -eo pipefail

# ── CUDA module ──────────────────────────────────────────────────────────────
module load cuda || true

# ── Conda activation ────────────────────────────────────────────────────────
# Conda activation scripts may call `which` for optional tools (e.g. fi_info)
# that return exit code 1 when absent, which kills the script under set -e.
# Also disable -u because MKL scripts reference unset variables.
set +eu
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate inr
set -eu

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

# ── Sanity check ────────────────────────────────────────────────────────────
: "${EXP:?ERROR: EXP env var is not set}"
: "${NAME:?ERROR: NAME env var is not set}"

mkdir -p logs/slurm

# ── Done-file / lock: only the first scheduled copy actually runs ─────────────
DONE_MARKER="${DONE_MARKER:-}"
if [[ -n "${DONE_MARKER}" ]]; then
    if [[ -f "${DONE_MARKER}" ]]; then
        echo "Already completed by another instance (${DONE_MARKER}). Exiting."
        exit 0
    fi
    LOCK_FILE="${DONE_MARKER%.done}.lock"
    exec 9>"${LOCK_FILE}"
    if ! flock -n 9; then
        echo "Another instance is already running. Exiting."
        exit 0
    fi
fi

echo "========================================"
echo " Job     : ${SLURM_JOB_NAME} (${SLURM_JOB_ID})"
echo " Host    : $(hostname)"
echo " GPU     : ${CUDA_VISIBLE_DEVICES:-<Slurm-assigned>}"
echo " Exp     : ${EXP}  Name: ${NAME}"
echo " Started : $(date)"
echo "========================================"

python src/experiments/suite_runner.py \
    --exp "${EXP}" \
    --name "${NAME}" \
    --config_base_path "$(pwd)/src"

echo "========================================"
echo " Finished: $(date)"
echo "========================================"

# Mark done and release lock
if [[ -n "${DONE_MARKER}" ]]; then
    touch "${DONE_MARKER}"
    flock -u 9
fi
