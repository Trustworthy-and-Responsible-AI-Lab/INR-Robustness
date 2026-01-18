#!/bin/bash
# Generate samples from a trained model

# Update these paths
# MODEL_PATH="path/to/model050000.pt"  # Your trained model checkpoint
# MODEL_PATH="/tmp/openai-2026-01-05-17-22-20-317717/model220000.pt"
MODEL_PATH="/tmp/openai-2026-01-06-08-57-58-211292/model160000.pt"
OUTPUT_PATH="samples_mnist.png"

# Must match your training config
MODEL_FLAGS="--image_size 28 --in_channels 1 --num_channels 128 --num_res_blocks 2 --learn_sigma True --attention_resolutions 14,7"
DIFFUSION_FLAGS="--diffusion_steps 1000 --noise_schedule cosine --use_kl True"
SAMPLE_FLAGS="--num_samples 64 --batch_size 16 --grid_size 8"

torchrun --nproc_per_node=1 --master_port=4131 image_sample.py --model_path $MODEL_PATH --output_path $OUTPUT_PATH $MODEL_FLAGS $DIFFUSION_FLAGS $SAMPLE_FLAGS
