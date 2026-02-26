#!/bin/bash
# Shared functions sourced by all submit_exp*.sh scripts.
#
# Wall-time policy (determined from active attack_type in YAML):
#   i2i-fd / i2i-hypernet / i2e-fd  →  surrogate training  →  72h (2-3 days)
#   i2i-naive / i2e-naive            →  PGD only            →  48h
#   gaussian / transfer / other      →  fast evaluation     →  48h

# ── Paths (set relative to this lib) ────────────────────────────────────────
LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${LIB_DIR}")"
JOB_SCRIPT="${LIB_DIR}/job.sh"
JOB_DIRECT="${LIB_DIR}/job_direct.sh"

# Callers may set DRY_RUN=true before sourcing or after
DRY_RUN="${DRY_RUN:-false}"

# ── Account/partition pairs (preference order) ───────────────────────────────
# Format: "account:partition"
# All copies are submitted; the first one scheduled wins (others exit via
# done-file check). Partitions within an account can be comma-separated.
ACCOUNT_PARTITION_PAIRS=(
    "eecs:dgx2"
    "sail:sail"
    "eecs:gpu"
)

# ── get_time <config_yaml_path> ──────────────────────────────────────────────
# Returns the appropriate --time value by reading active attack_type lines.
get_time() {
    local config_path="$1"
    if [[ ! -f "$config_path" ]]; then
        echo "48:00:00"; return
    fi
    # Only non-commented attack_type entries
    local attacks
    attacks=$(grep -E '^\s+attack_type:' "$config_path" | grep -v '^\s*#' | awk '{print $2}')
    if echo "$attacks" | grep -qE 'i2i-fd|i2i-hypernet|i2e-fd'; then
        echo "72:00:00"
    elif echo "$attacks" | grep -qE 'i2i-naive|i2e-naive'; then
        echo "48:00:00"
    else
        echo "48:00:00"
    fi
}

# ── get_cpus <partition> ─────────────────────────────────────────────────────
# Returns --cpus-per-task for the given partition.
#   gpu  : 4  (smaller nodes, fewer cores available per job)
#   others: 8
get_cpus() {
    local partition="$1"
    if [[ "${partition}" == "gpu" ]]; then
        echo "4"
    else
        echo "8"
    fi
}

# ── _sbatch_all <job_name> <time> <done_marker> <extra_export> <script> ──────
# Internal helper: submit <script> to every account/partition pair.
_sbatch_all() {
    local job_name="$1" time="$2" done_marker="$3" extra_export="$4" script="$5"
    for pair in "${ACCOUNT_PARTITION_PAIRS[@]}"; do
        local account="${pair%%:*}"
        local partition="${pair##*:}"
        local cpus; cpus=$(get_cpus "${partition}")
        local cmd=(
            sbatch
            --job-name="${job_name}"
            --chdir="${ROOT_DIR}"
            --account="${account}"
            --partition="${partition}"
            --time="${time}"
            --cpus-per-task="${cpus}"
            --export="ALL,DONE_MARKER=${done_marker},${extra_export}"
            "${script}"
        )
        if $DRY_RUN; then
            echo "  [DRY-RUN] [${account}/${partition}] ${cmd[*]}"
        else
            "${cmd[@]}"
            echo "  → queued on ${account}/${partition}"
        fi
    done
}

# ── submit <exp_num> <suite_name> ────────────────────────────────────────────
submit() {
    local exp="$1" name="$2"
    local config="${ROOT_DIR}/src/experiments/configs/suites/exp${exp}/exp${exp}_${name}.yaml"
    local time; time=$(get_time "$config")
    local job_name="e${exp}_${name}"
    local done_marker="${ROOT_DIR}/logs/slurm/${job_name}.done"

    echo "Submitting [${time}]: exp${exp} / ${name}"
    _sbatch_all "${job_name}" "${time}" "${done_marker}" "EXP=${exp},NAME=${name}" "${JOB_SCRIPT}"
}

# ── submit_direct <config_rel> <job_name> ────────────────────────────────────
submit_direct() {
    local config_rel="$1" job_name="$2"
    local config="${ROOT_DIR}/src/experiments/configs/suites/${config_rel}"
    local time; time=$(get_time "$config")
    local done_marker="${ROOT_DIR}/logs/slurm/${job_name}.done"

    echo "Submitting direct [${time}]: ${config_rel}"
    _sbatch_all "${job_name}" "${time}" "${done_marker}" "CONFIG_REL=${config_rel}" "${JOB_DIRECT}"
}
