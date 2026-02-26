#!/bin/bash
# Generate SIREN INRs for all datasets.
# Must be run BEFORE any experiment suite (suite_runner.py reads from assets/sirens/).
#
# Pipeline per dataset:
#   1) shared_init  — one shared initialization, fit all images
#   2) random_init  — independent random init per image
#   3) init_pool    — pool of N random inits; each image picks one at random
#
# Saved to: {NFS_ROOT}/assets/sirens/depth1_width32_scale30/{dataset}/
#
# Usage (submit all):
#   bash slurm/make_inrs.sh
#
# Usage (single dataset, e.g., mnist):
#   bash slurm/make_inrs.sh mnist

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"

NFS_ROOT=/nfs/stak/users/hongsa/INR-Robustness
DATA_PATH="${NFS_ROOT}/assets/raw"
SIREN_PATH="${NFS_ROOT}/assets/sirens"

# Which datasets to generate (override with positional args)
DATASETS=("${@:-mnist fashion cifar}")
if [[ $# -gt 0 ]]; then
    DATASETS=("$@")
else
    DATASETS=(mnist fashion cifar)
fi

# Pool sizes per dataset (paper: 10 for mnist/fashion, 20 for cifar)
declare -A POOL_SIZE=([mnist]=10 [fashion]=10 [cifar]=20)

# Account/partition pairs — same order as lib.sh
ACCOUNT_PARTITION_PAIRS=(
    "eecs:dgx2"
    "sail:sail"
    "eecs:gpu"
)

# ── Submit helper ─────────────────────────────────────────────────────────────
# Submits to every account/partition pair. The first job that gets scheduled
# acquires an flock and runs; the rest see the done-file and exit immediately.
submit_inr_job() {
    local dataset="$1"
    local init_mode="$2"
    local num_inits="${3:-10}"
    local force_test="${4:-0}"
    local job_name="inr_${dataset}_${init_mode}"
    local done_marker="${ROOT_DIR}/logs/slurm/${job_name}.done"

    echo "Submitting: ${dataset} / ${init_mode}"
    for pair in "${ACCOUNT_PARTITION_PAIRS[@]}"; do
        local account="${pair%%:*}"
        local partition="${pair##*:}"
        local cpus=8
        [[ "${partition}" == "gpu" ]] && cpus=4
        sbatch \
            --job-name="${job_name}" \
            --chdir="${ROOT_DIR}" \
            --account="${account}" \
            --partition="${partition}" \
            --cpus-per-task="${cpus}" \
            --export="ALL,DONE_MARKER=${done_marker},DATASET=${dataset},INIT_MODE=${init_mode},NUM_INITS=${num_inits},FORCE_TEST_FROM_TRAIN=${force_test},DATA_PATH=${DATA_PATH},SIREN_PATH=${SIREN_PATH},ROOT_DIR=${ROOT_DIR}" \
            "${SCRIPT_DIR}/job_inr.sh"
        echo "  → queued on ${account}/${partition}"
    done
}

# ── Submit jobs ───────────────────────────────────────────────────────────────
mkdir -p "${ROOT_DIR}/logs/slurm"

for DATASET in "${DATASETS[@]}"; do
    echo "--- Dataset: ${DATASET} ---"
    POOL="${POOL_SIZE[${DATASET}]}"

    # 1) shared_init
    submit_inr_job "${DATASET}" "shared_init"

    # 2) random_init  (test samples reuse one of the training seeds)
    submit_inr_job "${DATASET}" "random_init" 10 1

    # 3) init_pool
    submit_inr_job "${DATASET}" "init_pool" "${POOL}"
done

echo ""
echo "Monitor with: squeue -u \$USER"
echo "Logs in: ${ROOT_DIR}/logs/slurm/"
