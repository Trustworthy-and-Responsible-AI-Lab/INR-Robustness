#!/bin/bash
# Submit exp2 jobs (ablation studies).
# Wall-time is auto-determined from each config's active attack_type.
#
# Usage:
#   bash slurm/submit_exp2.sh [--dry-run]

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

EXP=2

# ── A) Main model sweeps ─────────────────────────────────────────────────
echo "--- A) Main model sweeps ---"
submit "${EXP}" "nfn"        # gaussian            → 24h
submit "${EXP}" "nft"        # all attacks         → 72h
submit "${EXP}" "dws"        # i2i-naive + i2i-fd  → 72h
submit "${EXP}" "scalegmn"   # all attacks         → 72h
submit "${EXP}" "nft_scale"  # all attacks         → 72h
submit "${EXP}" "nft_embedding_dim"  # all attacks → 72h

submit "${EXP}" "i2i-fd"     # → 72h
submit "${EXP}" "i2i-naive"  # → 48h

# inr2vec-specific (run all attack types)
submit "${EXP}" "inr2vec_i2i-fd"    # → 72h
submit "${EXP}" "inr2vec_i2i-naive" # → 72h (also has i2i-fd)

# Variant sweeps (mixed attack types)
submit "${EXP}" "i2i-naive_nft"        # → 72h (i2i-fd included)
submit "${EXP}" "i2i-naive_dws_depth3" # → 72h (i2i-fd included)
submit "${EXP}" "i2i-naive_dws_width64" # → 72h (i2i-fd included)

# ── B) INR architecture ablations ────────────────────────────────────────
echo "--- B) INR architecture ablations ---"
# NFT: 6 variants
for IDX in 1 2 3 4 5 6; do
    submit "${EXP}" "inr_ablation_nft_${IDX}"
    # 1,2,3 → 72h (i2i-hyper/i2i-fd);  4,5 → 48h (naive);  6 → 72h (i2e-fd)
done
# NFN: 3 variants
for IDX in 1 2 3; do
    submit "${EXP}" "inr_ablation_nfn_${IDX}"   # all → 72h
done
# DWS: 2 variants
for IDX in 1 2; do
    submit "${EXP}" "inr_ablation_dws_${IDX}"   # all → 72h
done
# ScaleGMN: 4 variants
for IDX in 1 2 3 4; do
    submit "${EXP}" "inr_ablation_scalegmn_${IDX}" # all → 72h
done
# INR2Vec: 3 variants
for IDX in 1 2 3; do
    submit "${EXP}" "inr_ablation_inr2vec_${IDX}"  # → 72h (i2e-fd / i2i-fd)
done

# ── C) Embedding dimension ablations ─────────────────────────────────────
echo "--- C) Embedding dimension ablations ---"
# NFT embedding dim
for NAME in embedding_dim_nft embedding_dim_nft_cifar embedding_dim_nft_fashion; do
    submit "${EXP}" "${NAME}"  # → 72h (i2i-hyper / i2i-fd)
done
# i2e-naive × nft × dim × dataset  → 48h each
for DATASET in mnist_64 mnist_128 fashion_64 fashion_128 cifar_64 cifar_128; do
    submit "${EXP}" "embedding_dim_i2e-naive_nft_${DATASET}"
done
# i2i-hyper × nft × dim  → 72h each
for NAME in \
    embedding_dim_i2i-hyper_nft \
    embedding_dim_i2i-hyper_nftm \
    embedding_dim_i2i-hyper_nft_fashion \
    embedding_dim_i2i-hyper_nft_mnist_64 \
    embedding_dim_i2i-hyper_nft_mnist_128 \
    embedding_dim_i2i-hyper_nft_cifar_64 \
    embedding_dim_i2i-hyper_nft_cifar_128512; do
    submit "${EXP}" "${NAME}"
done
# i2i-naive × nft dim  → 48h
submit "${EXP}" "embedding_dim_i2i-naive_nft"
# inr2vec embedding dim (i2e-naive + i2e-fd)  → 72h each
for NAME in \
    inr2vec_embedding_dim_mnist \
    inr2vec_embedding_dim_mnist_512 \
    inr2vec_embedding_dim_fashion \
    inr2vec_embedding_dim_fashion_512 \
    inr2vec_embedding_dim_cifar \
    inr2vec_embedding_dim_cifar_512 \
    inr2vec_embedding_dim_i2e_fd_mnist \
    inr2vec_embedding_dim_i2e_fd_fashion; do
    submit "${EXP}" "${NAME}"
done

# ── D) Number-of-INRs ablations (subdirectory configs) ───────────────────
echo "--- D) Num-INRs ablations (direct config path) ---"
for CFG in \
    exp2/num_inrs/dws_mnist \
    exp2/num_inrs/dws_fashion \
    exp2/num_inrs/dws_cifar \
    exp2/num_inrs/dws_cifar_2 \
    exp2/num_inrs/nft_mnist \
    exp2/num_inrs/nft_fashion \
    exp2/num_inrs/nft_cifar \
    exp2/num_inrs/nft_cifar_2 \
    exp2/num_inrs/nft_cifar_4 \
    exp2/num_inrs/nfn_mnist \
    exp2/num_inrs/nfn_fashion \
    exp2/num_inrs/nfn_cifar \
    exp2/num_inrs/nfn_cifar_2 \
    exp2/num_inrs/nfn_cifar_4 \
    exp2/num_inrs/scalegmn_mnist \
    exp2/num_inrs/scalegmn_fashion \
    exp2/num_inrs/scalegmn_cifar \
    exp2/num_inrs/scalegmn_cifar_2 \
    exp2/num_inrs/scalegmn_cifar_4 \
    exp2/num_inrs/inr2vec_cifar_2; do
    submit_direct "${CFG}.yaml" "e2_$(basename "${CFG}")"
done
