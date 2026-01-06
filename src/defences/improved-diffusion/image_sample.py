"""
Generate samples from a trained diffusion model.
"""

import argparse
import os

import torch as th
import numpy as np
from PIL import Image

from improved_diffusion import dist_util
from improved_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)


def main():
    args = create_argparser().parse_args()

    dist_util.setup_dist()

    print("Creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.load_state_dict(
        th.load(args.model_path, map_location="cpu")
    )
    model.to(dist_util.dev())
    model.eval()

    print(f"Sampling {args.num_samples} images...")
    all_images = []

    batch_size = args.batch_size
    num_batches = (args.num_samples + batch_size - 1) // batch_size

    for i in range(num_batches):
        current_batch_size = min(batch_size, args.num_samples - len(all_images))

        # Sample from the model
        sample = diffusion.p_sample_loop(
            model,
            (current_batch_size, args.in_channels, args.image_size, args.image_size),
            clip_denoised=args.clip_denoised,
            model_kwargs={},
            progress=True,
        )

        # Convert to numpy and scale to [0, 255]
        sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
        sample = sample.permute(0, 2, 3, 1).cpu().numpy()
        all_images.append(sample)

        print(f"Batch {i+1}/{num_batches} done")

    all_images = np.concatenate(all_images, axis=0)
    all_images = all_images[:args.num_samples]  # Trim to exact count

    # Save as grid
    save_image_grid(all_images, args.output_path, args.grid_size)
    print(f"Saved {args.num_samples} samples to {args.output_path}")


def save_image_grid(images, output_path, grid_size=8):
    """Save images as a grid."""
    n = min(len(images), grid_size * grid_size)
    h, w, c = images[0].shape

    grid_h = min(grid_size, int(np.ceil(np.sqrt(n))))
    grid_w = min(grid_size, int(np.ceil(n / grid_h)))

    if c == 1:
        grid = np.zeros((grid_h * h, grid_w * w), dtype=np.uint8)
        for i in range(min(n, grid_h * grid_w)):
            row, col = i // grid_w, i % grid_w
            grid[row*h:(row+1)*h, col*w:(col+1)*w] = images[i][:, :, 0]
        img = Image.fromarray(grid, mode='L')
    else:
        grid = np.zeros((grid_h * h, grid_w * w, c), dtype=np.uint8)
        for i in range(min(n, grid_h * grid_w)):
            row, col = i // grid_w, i % grid_w
            grid[row*h:(row+1)*h, col*w:(col+1)*w] = images[i]
        img = Image.fromarray(grid)

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    img.save(output_path)


def create_argparser():
    defaults = dict(
        model_path="",
        output_path="samples.png",
        num_samples=64,
        batch_size=16,
        clip_denoised=True,
        grid_size=8,
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
