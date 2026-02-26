#!/bin/bash
# Slurm job script for INR generation (make_inr_init.py).
# Submitted by make_inrs.sh via:
#   sbatch --export=DATASET=...,INIT_MODE=...,EXTRA_ARGS=...,DATA_PATH=...,SIREN_PATH=...,ROOT_DIR=...
#          slurm/job_inr.sh

#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.err
#SBATCH --partition=gpu,eecs
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -eo pipefail

set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate inr
set -u

: "${DATASET:?ERROR: DATASET is not set}"
: "${INIT_MODE:?ERROR: INIT_MODE is not set}"
: "${DATA_PATH:?ERROR: DATA_PATH is not set}"
: "${SIREN_PATH:?ERROR: SIREN_PATH is not set}"
: "${ROOT_DIR:?ERROR: ROOT_DIR is not set}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "${ROOT_DIR}/logs/slurm"

echo "========================================"
echo " Job     : ${SLURM_JOB_NAME} (${SLURM_JOB_ID})"
echo " Host    : $(hostname)"
echo " Dataset : ${DATASET}"
echo " Mode    : ${INIT_MODE}"
echo " Extra   : ${EXTRA_ARGS}"
echo " Started : $(date)"
echo "========================================"

cd "${ROOT_DIR}/src/inr"   # siren_utils.py must be importable from here

# shellcheck disable=SC2086
python make_inr_init.py \
    --dataset_name "${DATASET}" \
    --hidden_layers 1 \
    --hidden_features 32 \
    --first_omega_0 30 \
    --hidden_omega_0 30 \
    --total_steps 5000 \
    --bs 64 \
    --data_path "${DATA_PATH}" \
    --siren_path "${SIREN_PATH}" \
    --init_mode "${INIT_MODE}" \
    ${EXTRA_ARGS}

echo "========================================"
echo " Finished: $(date)"
echo "========================================"
