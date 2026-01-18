set -x

device=$1
exp=$2
attack=$3
victim=$4
wandb=$5

CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name ${attack}_${victim} --wandb $wandb >> logs/exp_${exp}_${attack}_${victim}.log 2>&1 
# CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name denoising_surrogate_i2i-hypernet_1e-04_new --wandb False >> logs/exp_5_denoising_surrogate_i2i-hypernet_1e-04_new.log 2>&1 
# CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name denoising_surrogate_i2i-hypernet_1e-04 --wandb False >> logs/exp_5_denoising_surrogate_i2i-hypernet_1e-04.log 2>&1 
# CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name denoising_surrogate_i2i-hypernet_5e-05 --wandb False >> logs/exp_5_denoising_surrogate_i2i-hypernet_5e-05.log 2>&1 

# for name in inr2vec_i2e-fd # inr2vec_i2i-fd  # 
# do
#     CUDA_VISIBLE_DEVICES=$1 python src/experiments/suite_runner.py --exp $exp --name $name >> logs/exp_${exp}_${name}.log 2>&1 
# done
