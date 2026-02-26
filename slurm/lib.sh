#!/bin/bash
# Shared functions sourced by all submit_exp*.sh scripts.
#
# Wall-time policy (determined from active attack_type in YAML):
#   i2i-fd / i2i-hypernet / i2e-fd  →  surrogate training  →  72h (2-3 days)
#   i2i-naive / i2e-naive            →  PGD only            →  48h
#   gaussian / transfer / other      →  fast evaluation     →  24h

# ── Paths (set relative to this lib) ────────────────────────────────────────
LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${LIB_DIR}")"
JOB_SCRIPT="${LIB_DIR}/job.sh"
JOB_DIRECT="${LIB_DIR}/job_direct.sh"

# Callers may set DRY_RUN=true before sourcing or after
DRY_RUN="${DRY_RUN:-false}"

# ── get_time <config_yaml_path> ──────────────────────────────────────────────
# Returns the appropriate --time value by reading active attack_type lines.
get_time() {
    local config_path="$1"
    if [[ ! -f "$config_path" ]]; then
        echo "24:00:00"; return
    fi
    # Only non-commented attack_type entries
    local attacks
    attacks=$(grep -E '^\s+attack_type:' "$config_path" | grep -v '^\s*#' | awk '{print $2}')
    if echo "$attacks" | grep -qE 'i2i-fd|i2i-hypernet|i2e-fd'; then
        echo "72:00:00"
    elif echo "$attacks" | grep -qE 'i2i-naive|i2e-naive'; then
        echo "48:00:00"
    else
        echo "24:00:00"
    fi
}

# ── submit <exp_num> <suite_name> ────────────────────────────────────────────
# Resolves src/experiments/configs/suites/exp{N}/exp{N}_{name}.yaml,
# picks wall-time from get_time(), then calls sbatch.
submit() {
    local exp="$1" name="$2"
    local config="${ROOT_DIR}/src/experiments/configs/suites/exp${exp}/exp${exp}_${name}.yaml"
    local time; time=$(get_time "$config")
    local cmd=(
        sbatch
        --job-name="e${exp}_${name}"
        --chdir="${ROOT_DIR}"
        --time="${time}"
        --export="ALL,EXP=${exp},NAME=${name}"
        "${JOB_SCRIPT}"
    )
    if $DRY_RUN; then
        echo "[DRY-RUN] [${time}] ${cmd[*]}"
    else
        "${cmd[@]}"
        echo "Submitted [${time}]: exp${exp} / ${name}"
    fi
}

# ── submit_direct <config_rel> <job_name> ────────────────────────────────────
# For configs in subdirectories that don't follow the standard naming pattern
# (e.g., exp2/num_inrs/dws_mnist.yaml).
# config_rel is relative to src/experiments/configs/suites/.
submit_direct() {
    local config_rel="$1" job_name="$2"
    local config="${ROOT_DIR}/src/experiments/configs/suites/${config_rel}"
    local time; time=$(get_time "$config")
    local cmd=(
        sbatch
        --job-name="${job_name}"
        --chdir="${ROOT_DIR}"
        --time="${time}"
        --export="ALL,CONFIG_REL=${config_rel}"
        "${JOB_DIRECT}"
    )
    if $DRY_RUN; then
        echo "[DRY-RUN] [${time}] ${cmd[*]}"
    else
        "${cmd[@]}"
        echo "Submitted direct [${time}]: ${config_rel}"
    fi
}
