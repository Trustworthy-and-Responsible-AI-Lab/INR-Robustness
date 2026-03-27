set -x

device=$1
exp=$2
name=$3
wandb_flag=${4:+--wandb}
exp_name=$5

# for name in dws inr2vec mlp_fixed mlp_random nfn
# for name in mlp_aug inr2vec_random nfn_random nft_random 
# for name in  inr2vec_random mlp_random # scalegmn_fixed
# for name in nfn dws inr2vec  scalegmn nft
# for name in nfn_random_init_bz_no_isfirst # inr2vec_random_init_bz_no_isfirst #  #  nft_random_init_bz_no_isfirst 
# do
    # mkdir -p logs/exp_${exp}/random_init_bz_no_isfirst/
<<<<<<< Updated upstream
mkdir -p rebuttal/logs/shapenet
CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name $name $wandb_flag --config_base_path /workspace/INR-Robustness/src >> rebuttal/logs/shapenet/${name}.log 2>&1 
=======
mkdir -p rebuttal/logs/${exp_name}/
CUDA_VISIBLE_DEVICES=$device python src/experiments/suite_runner.py --exp $exp --name $name $wandb_flag --config_base_path /workspace/INR-Robustness/src >> rebuttal/logs/${exp_name}/${name}.log 2>&1 
>>>>>>> Stashed changes
# done
