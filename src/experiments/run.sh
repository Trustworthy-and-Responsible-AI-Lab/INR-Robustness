set -x

device=$1
exp=$2
name=$3
wandb=$4

CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name $name --wandb $wandb >> logs/exp_${exp}_${name}.log 2>&1 

# for name in inr2vec_i2e-fd # inr2vec_i2i-fd  # 
# do
#     CUDA_VISIBLE_DEVICES=$1 python src/experiments/suite_runner.py --exp $exp --name $name >> logs/exp_${exp}_${name}.log 2>&1 
# done
