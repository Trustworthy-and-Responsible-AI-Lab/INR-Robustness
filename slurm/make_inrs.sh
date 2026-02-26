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

# ── Job template (inline sbatch) ─────────────────────────────────────────────
submit_inr_job() {
    local dataset="$1"
    local init_mode="$2"
    local extra_args="${3:-}"
    local job_name="inr_${dataset}_${init_mode}"

    sbatch \
        --job-name="${job_name}" \
        --partition=gpu,eecs \
        --gres=gpu:1 \
        --cpus-per-task=8 \
        --mem=32G \
        --time=24:00:00 \
        --output="${ROOT_DIR}/logs/slurm/${job_name}_%j.out" \
        --error="${ROOT_DIR}/logs/slurm/${job_name}_%j.err" \
        --wrap="
set +u
source \"\$(conda info --base)/etc/profile.d/conda.sh\"
conda activate inr
set -u

mkdir -p '${ROOT_DIR}/logs/slurm'
cd '${ROOT_DIR}/src/inr'   # siren_utils.py must be importable from here

echo '=== make_inr: dataset=${dataset} init_mode=${init_mode} ==='
echo 'Started: '\$(date)

python make_inr_init.py \
    --dataset_name '${dataset}' \
    --hidden_layers 1 \
    --hidden_features 32 \
    --first_omega_0 30 \
    --hidden_omega_0 30 \
    --total_steps 5000 \
    --bs 64 \
    --data_path '${DATA_PATH}' \
    --siren_path '${SIREN_PATH}' \
    --init_mode '${init_mode}' \
    ${extra_args}

echo 'Finished: '\$(date)
"
    echo "Submitted: ${dataset} / ${init_mode} ${extra_args}"
}

# ── Submit jobs ───────────────────────────────────────────────────────────────
mkdir -p "${ROOT_DIR}/logs/slurm"

for DATASET in "${DATASETS[@]}"; do
    echo "--- Dataset: ${DATASET} ---"
    POOL="${POOL_SIZE[${DATASET}]}"

    # 1) shared_init
    submit_inr_job "${DATASET}" "shared_init"

    # 2) random_init  (test samples reuse one of the training seeds)
    submit_inr_job "${DATASET}" "random_init" "--force_test_from_train"

    # 3) init_pool
    submit_inr_job "${DATASET}" "init_pool" "--num_inits ${POOL}"
done

echo ""
echo "Monitor with: squeue -u \$USER"
echo "Logs in: ${ROOT_DIR}/logs/slurm/"
