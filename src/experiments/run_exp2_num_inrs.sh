#!/usr/bin/env bash

# set -x

NUM_DEVICE=$1
mkdir -p logs

# run all in series (3 * 4 = 12 experiments)
cur_dev=0
for victim in dws nfn nft scalegmn; do
for dataset in cifar; do 				# fashion mnist; do
    name="${victim}_${dataset}"
    CUDA_VISIBLE_DEVICES=$cur_dev nohup python src/experiments/suite_runner.py \
		--name suites/exp2/num_inrs/$name \
		--config_base_path /nfs/stak/users/hongsa/INR-Robustness/src > logs/$name.log 2>&1 &
	cur_dev=$(( (cur_dev + 1) % $NUM_DEVICE ))
done
done
