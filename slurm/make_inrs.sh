#!/bin/bash
# Generate SIREN INRs for all datasets.
# Must be run BEFORE any experiment suite (suite_runner.py reads from assets/sirens/).
#
# Pipeline per dataset:
#   1) shared_init  — one shared initialization, fit all images
#   2) random_init  — independent random init per image
#   3) init_pool    — pool of N random inits; each image uses the best one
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

# ── Submit helper ─────────────────────────────────────────────────────────────
# Extra options (NUM_INITS, FORCE_TEST_FROM_TRAIN) are passed as separate
# scalar variables so that --export values never contain spaces.
submit_inr_job() {
    local dataset="$1"
    local init_mode="$2"
    local num_inits="${3:-10}"
    local force_test="${4:-0}"
    local job_name="inr_${dataset}_${init_mode}"

    sbatch \
        --job-name="${job_name}" \
        --chdir="${ROOT_DIR}" \
        --export="ALL,DATASET=${dataset},INIT_MODE=${init_mode},NUM_INITS=${num_inits},FORCE_TEST_FROM_TRAIN=${force_test},DATA_PATH=${DATA_PATH},SIREN_PATH=${SIREN_PATH},ROOT_DIR=${ROOT_DIR}" \
        "${SCRIPT_DIR}/job_inr.sh"

    echo "Submitted: ${dataset} / ${init_mode} (num_inits=${num_inits}, force_test=${force_test})"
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
