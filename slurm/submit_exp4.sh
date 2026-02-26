#!/bin/bash
# Submit exp4 jobs (attack space analysis).
# Wall-time is auto-determined from each config's active attack_type.
#
# Usage:
#   bash slurm/submit_exp4.sh [--dry-run]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

EXP=4

for NAME in all emb_space inr_space_inr2vec scalegmn; do
    submit "${EXP}" "${NAME}"
done
