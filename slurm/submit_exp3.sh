#!/bin/bash
# Submit exp3 jobs (cross-attack / detailed analysis).
# Wall-time is auto-determined from each config's active attack_type.
#
# Usage:
#   bash slurm/submit_exp3.sh [--dry-run]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

EXP=3

# ── i2i-fd variants → 72h ───────────────────────────────────────────────
echo "--- i2i-fd variants ---"
submit "${EXP}" "i2i-fd"
for NAME in i2i-fd_nft1 i2i-fd_nft2 i2i-fd_nft3 i2i-fd_nft4; do
    submit "${EXP}" "${NAME}"
done
submit "${EXP}" "i2i-fd_nfn"
submit "${EXP}" "i2i-fd_inr2vec"
submit "${EXP}" "i2i-fd_scalegmn"
for NAME in i2i-fd_fashion1 i2i-fd_fashion2 i2i-fd_fashion_inr2vec1; do
    submit "${EXP}" "${NAME}"
done
for NAME in i2i-fd_nft_adv_fd1 i2i-fd_nft_adv_fd2; do
    submit "${EXP}" "${NAME}"
done
submit "${EXP}" "i2i-fd_nft_no_recon"

# ── i2i-naive variants → 48h ─────────────────────────────────────────────
echo "--- i2i-naive variants ---"
submit "${EXP}" "i2i-naive"
for NAME in i2i-naive_fashion1 i2i-naive_fashion2; do
    submit "${EXP}" "${NAME}"
done
for NAME in nft_i2i-naive nfn_i2i-naive dws_i2i-naive scalegmn_i2i-naive inr2vec_i2i-naive; do
    submit "${EXP}" "${NAME}"
done

# ── i2i-hypernet variants → 72h ──────────────────────────────────────────
echo "--- i2i-hypernet variants ---"
submit "${EXP}" "i2i-hypernet"
submit "${EXP}" "i2i-hypernet_dws"
submit "${EXP}" "i2i-hypernet_fashion"
submit "${EXP}" "i2i-hypernet_scalegmn"
for NAME in i2i-hypernet-fd_nft1 i2i-hypernet-fd_nft2 i2i-hypernet-fd_nft3; do
    submit "${EXP}" "${NAME}"
done

# ── i2e attacks ──────────────────────────────────────────────────────────
echo "--- i2e variants ---"
submit "${EXP}" "i2e-naive"          # → 48h
submit "${EXP}" "i2e-naive_fashion"  # → 48h
submit "${EXP}" "i2e-naive_nft"      # → 48h
submit "${EXP}" "i2e-fd_nft"         # → 72h
submit "${EXP}" "i2e-fd_fashion"     # → 72h
submit "${EXP}" "i2e_inr2vec_mnist"  # → 72h (i2e-naive + i2e-fd)
submit "${EXP}" "nft_fashion_0.1"    # → 72h (i2e-fd + i2e-naive)

# ── Model-centric / transfer suites ──────────────────────────────────────
echo "--- Model-centric / transfer ---"
submit "${EXP}" "nfn"  # transfer → 24h
for NAME in \
    transfer_steps transfer_epsilon transfer_norm \
    transfer_cifar_10 transfer_fashion_30 transfer_mwt_steps; do
    submit "${EXP}" "${NAME}"  # → 24h
done

# ── FFN baseline (subdirectory configs) ──────────────────────────────────
echo "--- FFN baseline (direct config path) ---"
for CFG in exp3/ffn_dws_cifar exp3/ffn_nft_cifar; do
    submit_direct "${CFG}.yaml" "e3_$(basename "${CFG}")"
    # ffn configs have i2i-naive + i2i-fd → 72h via get_time()
done
