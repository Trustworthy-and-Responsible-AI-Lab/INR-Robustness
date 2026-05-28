set -x

device=$1
exp=$2
dataset_name=$3
name=$4
wandb_flag=${5:+--wandb}
exp_name=$6

# for name in inr2vec nfn dws scalegmn nft ; do
# for dataset_name in  cifar ; do
mkdir -p logs/${exp_name}/
CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name ${name}_${dataset_name} $wandb_flag --config_base_path /home/user/jayoung/INR-Robustness/src >> logs/${exp_name}/${name}_${dataset_name}.log 2>&1 
# done