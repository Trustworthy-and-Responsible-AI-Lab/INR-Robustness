#!/usr/bin/env bash
set -x
# set -euo pipefail

device=$1
data=$2
# for data in cifar fashion mnist; do
mkdir -p logs/make_inrs/${data}
for depth in 0 3; do
    CUDA_VISIBLE_DEVICES=$device python launch_make_inr.py --data_name ${data} --hidden_layers ${depth} > logs/make_inrs/${data}/d${depth}_w32_s30.log  
done

for width in 16 64; do
    CUDA_VISIBLE_DEVICES=$device python launch_make_inr.py --data_name ${data} --hidden_features ${width} > logs/make_inrs/${data}/d1_w${width}_s30.log  
done

for scale in 10 60; do
    CUDA_VISIBLE_DEVICES=$device python launch_make_inr.py --data_name ${data} --first_omega_0 ${scale} > logs/make_inrs/${data}/d1_w32_s${scale}.log  
done