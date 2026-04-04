set -x

device=$1
# exp=$2
# name=$3
# wandb_flag=${4:+--wandb}
model=$2
exp_name=$3

mkdir -p rebuttal/logs/rebuttal_surrogate_memory${exp_name}/
# for model in nfn_train; do #scalegmn nft inr2vec
exp=suites/exp1/rebuttal/rebuttal_surrogate_memory/exp1_${model}
CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --name $exp  --config_base_path /home/user/jayoung/INR-Robustness/src >> rebuttal/logs/rebuttal_surrogate_memory${exp_name}/${model}.log 2>&1 
# done
# 