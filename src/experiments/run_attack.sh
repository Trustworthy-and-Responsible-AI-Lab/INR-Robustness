set -x

device=$1
exp=$2
# name=$3
wandb_flag=${3:+--wandb}

for name in i2i-fd_fixed_surr_train_steps_20 i2i-fd_random_surr_train_steps_20 ; do
    CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name ${name} $wandb_flag --config_base_path /home/user/jayoung/INR-Robustness/src >> logs/exp_${exp}_${name}_attack.log 2>&1 
done
