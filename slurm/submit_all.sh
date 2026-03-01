#!/bin/bash
# Master submission script — launches all experiments in dependency order.
#
# Recommended order:
#   exp1 → exp2 → exp3 → exp4 → exp5
# Each exp can run independently; the ordering above reflects logical dependencies
# (e.g., exp3 ablates over trained surrogates from exp1/exp2).
#
# Usage:
#   bash slurm/submit_all.sh [--dry-run] [--exp 1 2 3 4 5]
#
# Examples:
#   bash slurm/submit_all.sh                   # submit everything
#   bash slurm/submit_all.sh --dry-run          # preview without submitting
#   bash slurm/submit_all.sh --exp 1 3          # submit only exp1 and exp3

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DRY_RUN=""
RUN_EXPS=(1 2 3 4 5)   # default: all

# ── Argument parsing ─────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN="--dry-run"; shift ;;
        --exp)
            shift
            RUN_EXPS=()
            while [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; do
                RUN_EXPS+=("$1"); shift
            done
            ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

echo "======================================"
echo " INR-Robustness — Slurm Submit All"
echo " Experiments : ${RUN_EXPS[*]}"
echo " Mode        : ${DRY_RUN:-live}"
echo "======================================"

for EXP in "${RUN_EXPS[@]}"; do
    echo ""
    echo ">>> Submitting exp${EXP} ..."
    bash "${SCRIPT_DIR}/submit_exp${EXP}.sh" ${DRY_RUN}
done

echo ""
echo "======================================"
echo " All submissions complete."
echo " Monitor with: squeue -u \$USER"
echo " Logs in    : logs/slurm/"
echo "======================================"
