#!/bin/bash
# Submit exp5 jobs (adversarial training).
# Wall-time is auto-determined from each config's active attack_type.
# All AT training/eval configs include i2i-fd or i2i-hypernet → 72h.
#
# Usage:
#   bash slurm/submit_exp5.sh [--dry-run]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

EXP=5

# ── AT training jobs (inr_at_* / emb_at) → 72h ───────────────────────────
for NAME in inr_at_nft inr_at_nfn inr_at_dws inr_at_scalegmn inr_at_inr2vec; do
    submit "${EXP}" "${NAME}"
done
submit "${EXP}" "emb_at"

# ── AT evaluation jobs (*_at) → 72h (all include i2i-fd / i2i-hyper) ─────
for NAME in nft_at nfn_at dws_at scalegmn_at inr2vec_at; do
    submit "${EXP}" "${NAME}"
done

# ── Non-AT baseline → 24h (gaussian only) ────────────────────────────────
submit "${EXP}" "nfn"
