set -x

device=$1
exp=$2
name=$3
wandb_flag=${4:+--wandb}
exp_name=$5

mkdir -p rebuttal/logs/${exp_name}/
CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name $name $wandb_flag --config_base_path /workspace/INR-Robustness/src >> rebuttal/logs/${exp_name}/${name}.log 2>&1 
