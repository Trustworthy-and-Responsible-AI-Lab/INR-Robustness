# Stable config for MNIST (28x28, 1 channel)
MODEL_FLAGS="--data_name mnist --image_size 28 --in_channels 1 --num_channels 128 --num_res_blocks 2 --learn_sigma True --dropout 0.1 --attention_resolutions 7"
DIFFUSION_FLAGS="--diffusion_steps 1000 --noise_schedule cosine"
TRAIN_FLAGS="--lr 2e-5 --batch_size 128 --schedule_sampler uniform"
WANDB_FLAGS="--use_wandb True --wandb_project inr-robustness-diffusion --wandb_run_name ddpm_mnist_28"
CUDA_VISIBLE_DEVICES=6 python image_train.py --data_dir /mnt/data0/jayoung/INR-Robustness/raw $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS $WANDB_FLAGS
