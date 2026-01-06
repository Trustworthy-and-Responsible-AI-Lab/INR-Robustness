# Stable config for 28x28 images (MNIST/Fashion-MNIST)
# Key changes from original:
#   - diffusion_steps: 4000 -> 1000 (4000 is overkill, causes SNR issues)
#   - use_kl: True -> False (KL loss has high variance)
#   - schedule_sampler: loss-second-moment -> uniform (avoids amplifying unstable timesteps)
#   - lr: 1e-4 -> 2e-5 (lower LR prevents explosion)
#   - dropout: 0.3 -> 0.1 (less variance)
#   - attention_resolutions: 14,7 -> 7 (simpler attention, 7x7 is enough)
#   - num_res_blocks: 3 -> 2 (simpler model for simple data)

# MODEL_FLAGS="--data_name fashion --image_size 28 --in_channels 1 --num_channels 128 --num_res_blocks 2 --learn_sigma True --dropout 0.1 --attention_resolutions 7"
# DIFFUSION_FLAGS="--diffusion_steps 1000 --noise_schedule cosine"
# TRAIN_FLAGS="--lr 2e-5 --batch_size 128 --schedule_sampler uniform"
# WANDB_FLAGS="--use_wandb True --wandb_project inr-robustness-diffusion --wandb_run_name ddpm_fashion_28"
# CUDA_VISIBLE_DEVICES=6 python image_train.py --data_dir /mnt/data0/jayoung/INR-Robustness/raw $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS $WANDB_FLAGS

MODEL_FLAGS="--data_name fashion --image_size 28 --in_channels 1 --num_channels 128 --num_res_blocks 2 --learn_sigma True --dropout 0.2 --attention_resolutions 14,7"
DIFFUSION_FLAGS="--diffusion_steps 1000 --noise_schedule cosine --use_kl True"
TRAIN_FLAGS="--lr 1e-4 --batch_size 128 --schedule_sampler loss-second-moment"
WANDB_FLAGS="--use_wandb True --wandb_project inr-robustness-diffusion --wandb_run_name ddpm_fashion_28"
CUDA_VISIBLE_DEVICES=7 python image_train.py --data_dir /mnt/data0/jayoung/INR-Robustness/raw $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS $WANDB_FLAGS




MODEL_FLAGS="--data_name mnist --image_size 28 --in_channels 1 --num_channels 128 --num_res_blocks 2 --learn_sigma True --dropout 0.2 --attention_resolutions 14,7"
DIFFUSION_FLAGS="--diffusion_steps 1000 --noise_schedule cosine --use_kl True"
TRAIN_FLAGS="--lr 1e-4 --batch_size 128 --schedule_sampler loss-second-moment"
WANDB_FLAGS="--use_wandb True --wandb_project inr-robustness-diffusion --wandb_run_name ddpm_mnist_28"
CUDA_VISIBLE_DEVICES=7 python image_train.py --data_dir /mnt/data0/jayoung/INR-Robustness/raw $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS $WANDB_FLAGS
