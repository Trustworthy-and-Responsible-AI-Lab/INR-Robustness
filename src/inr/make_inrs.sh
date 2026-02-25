#!/usr/bin/env bash
set -x
# set -euo pipefail

device=$1
data=$2
mkdir -p logs/make_inrs/d1_w32_s30
for data in cifar fashion mnist; do
    CUDA_VISIBLE_DEVICES=$device python make_inr_init.py --dataset_name ${data} --hidden_layers 1 --hidden_features 32 --first_omega_0 30 --hidden_omega_0 30 --init_mode shared_init > logs/make_inrs/d1_w32_s30/${data}_shared_init.log  
    CUDA_VISIBLE_DEVICES=$device python make_inr_init.py --dataset_name ${data} --hidden_layers 1 --hidden_features 32 --first_omega_0 30 --hidden_omega_0 30 --init_mode random_init > logs/make_inrs/d1_w32_s30/${data}_random_init.log  
done

for data in fashion mnist; do
    CUDA_VISIBLE_DEVICES=$device python make_inr_init.py --dataset_name ${data} --hidden_layers 1 --hidden_features 32 --first_omega_0 30 --hidden_omega_0 30 --init_mode init_pool --num_inits 10 > logs/make_inrs/d1_w32_s30/${data}_init_pool.log  
done
CUDA_VISIBLE_DEVICES=$device python make_inr_init.py --dataset_name cifar --hidden_layers 1 --hidden_features 32 --first_omega_0 30 --hidden_omega_0 30 --init_mode init_pool --num_inits 20 > logs/make_inrs/d1_w32_s30/cifar_init_pool.log  


# for depth in 0 3; do
#     CUDA_VISIBLE_DEVICES=$device python make_inr_init.py --dataset_name ${data} --hidden_layers ${depth} > logs/make_inrs/${data}/d${depth}_w32_s30.log  
# done

# for width in 16 64; do
#     CUDA_VISIBLE_DEVICES=$device python make_inr_init.py --dataset_name ${data} --hidden_features ${width} > logs/make_inrs/${data}/d1_w${width}_s30.log  
# done

# for scale in 10 60; do
#     CUDA_VISIBLE_DEVICES=$device python make_inr_init.py --dataset_name ${data} --first_omega_0 ${scale} > logs/make_inrs/${data}/d1_w32_s${scale}.log  
# done