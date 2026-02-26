#!/bin/bash
# Submit exp1 jobs (main results table).
# Wall-time is auto-determined from each config's active attack_type:
#   gaussian / transfer  → 24h
#   i2i-naive            → 48h
#   i2i-fd / i2i-hyper / i2e-fd → 72h
#
# Usage:
#   bash slurm/submit_exp1.sh [--dry-run]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

EXP=1

# ── Model-centric suites (attack_type: gaussian → 24h each) ─────────────
for NAME in nft nfn dws scalegmn inr2vec mwt; do
    submit "${EXP}" "${NAME}"
done

# ── Attack-centric suites ────────────────────────────────────────────────
submit "${EXP}" "i2i-fd"       # → 72h  (i2i-fd: surrogate training)
submit "${EXP}" "i2i-hyper"    # → 72h  (i2i-hypernet: epochs=300)
submit "${EXP}" "i2i-naive"    # → 48h  (i2i-naive: PGD only)
submit "${EXP}" "i2e_inr2vec"  # → 72h  (i2e-fd + i2e-naive)

# ── Fashion-specific suites (attack_type: transfer → 24h each) ──────────
submit "${EXP}" "fashion_all"
submit "${EXP}" "fashion_transfer"
