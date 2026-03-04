set -x

device=$1
exp=$2
name=$3
wandb_flag=${4:+--wandb}

CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name $name $wandb_flag >> logs/exp_${exp}_${name}.log 2>&1 
