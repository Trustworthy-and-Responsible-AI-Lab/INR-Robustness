"""
Test denoising capability of a trained diffusion model.
This is useful for evaluating the model as a defense mechanism.
"""

import argparse
import os

import torch as th
import numpy as np
from PIL import Image
from torchvision import datasets, transforms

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
    device = dist_util.dev()

    print("Creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.load_state_dict(th.load(args.model_path, map_location="cpu"))
    model.to(device)
    model.eval()

    # Load test images
    print("Loading test images...")
    if args.data_name == "mnist":
        dataset = datasets.MNIST(args.data_dir, train=False, download=True,
                                  transform=transforms.ToTensor())
    elif args.data_name == "fashion":
        dataset = datasets.FashionMNIST(args.data_dir, train=False, download=True,
                                         transform=transforms.ToTensor())
    else:
        raise ValueError(f"Unknown dataset: {args.data_name}")

    # Get a batch of images
    indices = np.random.choice(len(dataset), args.num_samples, replace=False)
    images = th.stack([dataset[i][0] for i in indices]).to(device)
    images = images * 2 - 1  # Scale to [-1, 1]

    print(f"Testing denoising on {args.num_samples} images...")

    # Add noise at specified timestep
    t = th.tensor([args.noise_timestep] * args.num_samples, device=device)
    noise = th.randn_like(images)
    noisy_images = diffusion.q_sample(images, t, noise=noise)

    # Denoise using DDPM
    denoised_images = denoise_with_diffusion(
        model, diffusion, noisy_images, args.noise_timestep, args.denoise_steps
    )

    # Compute metrics
    mse_noisy = ((noisy_images - images) ** 2).mean().item()
    mse_denoised = ((denoised_images - images) ** 2).mean().item()
    psnr_noisy = 10 * np.log10(4 / mse_noisy)  # 4 because range is [-1,1], so max diff^2 = 4
    psnr_denoised = 10 * np.log10(4 / mse_denoised)

    print(f"\n{'='*50}")
    print(f"Noise timestep: {args.noise_timestep}/{diffusion.num_timesteps}")
    print(f"Denoise steps: {args.denoise_steps}")
    print(f"{'='*50}")
    print(f"MSE  (noisy):    {mse_noisy:.4f}")
    print(f"MSE  (denoised): {mse_denoised:.4f}")
    print(f"PSNR (noisy):    {psnr_noisy:.2f} dB")
    print(f"PSNR (denoised): {psnr_denoised:.2f} dB")
    print(f"{'='*50}")

    if mse_denoised < mse_noisy:
        print("✅ Denoising improved the images!")
    else:
        print("❌ Denoising did not help (model may need more training)")

    # Save visualization
    save_comparison(images, noisy_images, denoised_images, args.output_path)
    print(f"\nSaved comparison to {args.output_path}")


def denoise_with_diffusion(model, diffusion, noisy_images, start_timestep, num_steps):
    """Denoise images starting from a specific timestep."""
    device = noisy_images.device
    batch_size = noisy_images.shape[0]

    # Start from noisy images at timestep t
    x = noisy_images.clone()

    # Compute step size
    step_size = max(1, start_timestep // num_steps)
    timesteps = list(range(start_timestep, 0, -step_size))[:num_steps]

    for t_val in timesteps:
        t = th.tensor([t_val] * batch_size, device=device)
        with th.no_grad():
            out = diffusion.p_sample(model, x, t, clip_denoised=True)
            x = out["sample"]

    return x


def save_comparison(original, noisy, denoised, output_path):
    """Save a comparison grid: original | noisy | denoised"""
    n = min(8, original.shape[0])

    def to_numpy(x):
        x = ((x + 1) * 127.5).clamp(0, 255).to(th.uint8)
        return x.permute(0, 2, 3, 1).cpu().numpy()

    orig_np = to_numpy(original[:n])
    noisy_np = to_numpy(noisy[:n])
    denoised_np = to_numpy(denoised[:n])

    h, w, c = orig_np[0].shape

    # Create grid: 3 rows (original, noisy, denoised) x n columns
    if c == 1:
        grid = np.zeros((3 * h + 20, n * w), dtype=np.uint8)
        for i in range(n):
            grid[0:h, i*w:(i+1)*w] = orig_np[i][:, :, 0]
            grid[h+10:2*h+10, i*w:(i+1)*w] = noisy_np[i][:, :, 0]
            grid[2*h+20:3*h+20, i*w:(i+1)*w] = denoised_np[i][:, :, 0]
        img = Image.fromarray(grid, mode='L')
    else:
        grid = np.zeros((3 * h + 20, n * w, c), dtype=np.uint8)
        for i in range(n):
            grid[0:h, i*w:(i+1)*w] = orig_np[i]
            grid[h+10:2*h+10, i*w:(i+1)*w] = noisy_np[i]
            grid[2*h+20:3*h+20, i*w:(i+1)*w] = denoised_np[i]
        img = Image.fromarray(grid)

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    img.save(output_path)


def create_argparser():
    defaults = dict(
        model_path="",
        data_name="fashion",
        data_dir="./data",
        output_path="denoise_test.png",
        num_samples=16,
        noise_timestep=100,  # Add noise at this timestep (higher = more noise)
        denoise_steps=100,   # Number of denoising steps
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
