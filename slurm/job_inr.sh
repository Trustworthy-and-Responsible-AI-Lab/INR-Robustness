#!/bin/bash
# Slurm job script for INR generation (make_inr_init.py).
# Submitted by make_inrs.sh via --export (no free-form string args to avoid
# sbatch splitting on spaces inside --export values).
#
# Exported variables:
#   DATASET                 — mnist | fashion | cifar
#   INIT_MODE               — shared_init | init_pool | random_init
#   DATA_PATH               — path to raw dataset root
#   SIREN_PATH              — path to sirens root
#   ROOT_DIR                — project root
#   NUM_INITS        (opt)  — pool size for init_pool mode
#   FORCE_TEST_FROM_TRAIN (opt) — 1 to enable, absent/0 to disable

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

# Conda activation scripts may call `which` for optional tools (e.g. fi_info)
# that return exit code 1 when absent, which kills the script under set -e.
# Also disable -u because MKL scripts reference unset variables.
set +eu
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate inr
set -eu

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

: "${DATASET:?ERROR: DATASET is not set}"
: "${INIT_MODE:?ERROR: INIT_MODE is not set}"
: "${DATA_PATH:?ERROR: DATA_PATH is not set}"
: "${SIREN_PATH:?ERROR: SIREN_PATH is not set}"
: "${ROOT_DIR:?ERROR: ROOT_DIR is not set}"
NUM_INITS="${NUM_INITS:-10}"
FORCE_TEST_FROM_TRAIN="${FORCE_TEST_FROM_TRAIN:-0}"

mkdir -p "${ROOT_DIR}/logs/slurm"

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
echo " Dataset : ${DATASET}"
echo " Mode    : ${INIT_MODE}"
echo " Started : $(date)"
echo " CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null \
    && echo " GPU OK" || echo " WARNING: nvidia-smi failed — no GPU?"
echo "========================================"

cd "${ROOT_DIR}/src/inr"   # siren_utils.py must be importable from here

# Build optional flags without any word-splitting risk
extra_flags=()
if [[ "${INIT_MODE}" == "init_pool" ]]; then
    extra_flags+=(--num_inits "${NUM_INITS}")
fi
if [[ "${FORCE_TEST_FROM_TRAIN}" == "1" ]]; then
    extra_flags+=(--force_test_from_train)
fi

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
    "${extra_flags[@]}"

echo "========================================"
echo " Finished: $(date)"
echo "========================================"

# Mark done and release lock
if [[ -n "${DONE_MARKER}" ]]; then
    touch "${DONE_MARKER}"
    flock -u 9
fi
