set -x

device=$1
# exp=$2
# name=$3
# wandb=$4

CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp 2 --name i2i-naive_dws_depth3  >> logs/exp_2_i2i-naive_dws_depth3.log 2>&1 
CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp 2 --name i2i-naive_dws_width64  >> logs/exp_2_i2i-naive_dws_width64.log 2>&1 

# for name in i2i-fd  # i2i-naive 
# do
#     CUDA_VISIBLE_DEVICES=$1 python src/experiments/suite_runner.py --exp 2 --name $name >> logs/exp_2_${name}.log 2>&1 
# done
