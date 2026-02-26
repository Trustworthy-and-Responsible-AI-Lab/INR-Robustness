#!/bin/bash
# Generic Slurm job script for INR-Robustness experiments.
# Called by submit_exp*.sh with:
#   --job-name=e{EXP}_{NAME}
#   --chdir=<project root>
#   --export=EXP=<N>,NAME=<name>
#
# Partition notes (available: dgx2, gpu, eecs, preempt, sail-gpu0):
#   gpu   : 7-day max, 8 GPU-days budget → default for eval/surrogate jobs
#   eecs  : same time/GPU limit, smaller RAM budget (250 GB-days) → fallback
#   dgx2  : 7-day max, 8 GPU-days budget, 1500 GB RAM → good for large jobs
#   preempt/sail-gpu0: preemptable, no checkpointing → not used by default
#
# Resource budget per job (1 GPU × 1 day = 1 GPU-day):
#   gpu/eecs : up to 8 simultaneous 1-GPU/1-day jobs before hitting budget
#   RAM      : 32 GB × 1 day = 32 GB-days per job (well within 750/250 GB-day budget)

#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
#SBATCH --partition=dgx2,sail-gpu0,gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00

set -eo pipefail

# ── Conda activation ────────────────────────────────────────────────────────
# MKL activate scripts reference $MKL_INTERFACE_LAYER before it is set,
# which triggers "unbound variable" under set -u. Disable -u for this block.
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate inr
set -u

# ── Sanity check ────────────────────────────────────────────────────────────
: "${EXP:?ERROR: EXP env var is not set}"
: "${NAME:?ERROR: NAME env var is not set}"

mkdir -p logs/slurm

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
