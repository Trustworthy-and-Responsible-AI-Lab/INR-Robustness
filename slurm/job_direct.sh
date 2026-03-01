#!/bin/bash
# Slurm job script for configs that live in subdirectories and don't
# follow the standard exp{N}/exp{N}_{name}.yaml naming convention
# (e.g., exp2/num_inrs/, exp2/ffn/).
#
# Called by lib.sh/_sbatch_all (via submit_direct) with:
#   --export=ALL,DONE_MARKER=<path>,CONFIG_REL=<path relative to src/experiments/configs/suites/>
# The path should include the .yaml extension.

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

: "${CONFIG_REL:?ERROR: CONFIG_REL env var is not set}"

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

CONFIG_PATH="src/experiments/configs/suites/${CONFIG_REL}"
OUTPUT_DIR="src/exp_results/$(dirname "${CONFIG_REL}")"

echo "========================================"
echo " Job     : ${SLURM_JOB_NAME} (${SLURM_JOB_ID})"
echo " Host    : $(hostname)"
echo " Config  : ${CONFIG_PATH}"
echo " Started : $(date)"
echo "========================================"

# suite_runner's CLI doesn't support arbitrary paths; invoke the class directly.
python - <<PYEOF
import sys, os
sys.path.insert(0, "src")
from experiments.suite_runner import ExperimentSuite

suite = ExperimentSuite(
    suite_config_path="${CONFIG_PATH}",
    output_dir="${OUTPUT_DIR}",
    wandb_enabled=False,
    base_path_override=os.path.abspath("."),
)
suite.run_suite()
PYEOF

echo "========================================"
echo " Finished: $(date)"
echo "========================================"

# Mark done and release lock
if [[ -n "${DONE_MARKER}" ]]; then
    touch "${DONE_MARKER}"
    flock -u 9
fi
