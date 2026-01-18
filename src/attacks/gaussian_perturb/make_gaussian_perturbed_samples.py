

import os
import math
import torch
import argparse
from tqdm import tqdm
from matplotlib import pyplot as plt
from typing import Tuple, Union

from .._PGDs import _l2_projection
from ..utils import load_data, BatchedINRBuilder, assert_within_eps, infer_eps_linf
# import wandb



def main(
    dataset_name: str,
    eps_pixel: float = None,
    steps: int = None,
    norm: str = None,
    hidden_features: int = 32,
    hidden_layers: int = 1,
    first_omega_0: float = 30.,
    hidden_omega_0: float = 30.,
    out_dir: str = None,
    base_path: str =None,
) -> Tuple[str, str, str]:
    """
    Generate Gaussian perturbed samples and corresponding INRs.

    Args:
        dataset_name: 'mnist', 'fashion', or 'cifar'
        eps_pixel: Perturbation epsilon (defaults to 0.3 for mnist, 0.03 for cifar)
        steps: Number of PGD steps (unused for Gaussian)
        norm: Norm type ('linf', 'l2')
        hidden_features: INR hidden features (width)
        hidden_layers: Number of INR hidden layers (depth)
        out_dir: Output directory (if None, uses default path)

    Returns:
        Tuple of (x_adv_out_dir, inr_adv_out_dir, inr_adv_prefix)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, testloader = load_data(dataset_name, data_path=os.path.join(base_path, "raw"))

    # eps_pixel = 0.3 if dataset_name == "mnist" else 0.03
    eps_pixel_scaled = (eps_pixel * 2) # for [-1, 1]
    # d = 3 * 32 * 32 if dataset_name == 'cifar' else 28 * 28
    sidelen = 32 if dataset_name == 'cifar' else 28
    c_out = 3 if dataset_name == 'cifar' else 1
    eps_l2 = math.sqrt(sidelen * sidelen * c_out) * eps_pixel_scaled

    # Use provided out_dir or default path
    if out_dir is None:
        x_adv_out_dir = os.path.join(base_path, "attacks", "gaussian", dataset_name)
        inr_adv_out_dir = os.path.join(base_path, "attacks", "gaussian", dataset_name)
    else:
        x_adv_out_dir = out_dir
        inr_adv_out_dir = out_dir
    os.makedirs(x_adv_out_dir, exist_ok=True)
    os.makedirs(inr_adv_out_dir, exist_ok=True)

    builder = BatchedINRBuilder(
                                sidelen=sidelen, 
                                hidden_features=hidden_features, 
                                hidden_layers=hidden_layers, 
                                c_out=c_out, 
                                first_omega_0=first_omega_0, 
                                hidden_omega_0=hidden_omega_0,
                                steps=5000, 
                                lr=5e-4, 
                                amp=True, 
                                device=device)
    x_advs = []
    offset = 0
    for i, (x, y) in tqdm(enumerate(testloader)):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # b) Gaussian noise on images (image space)
        x_adv = x + torch.randn_like(x) * eps_pixel_scaled
        x_adv = _l2_projection(x, eps_l2, x_adv)
        x_adv = torch.clamp(x_adv, -1.0, 1.0)

        pred_report = infer_eps_linf(x, x_adv, input_scale='-1,1')
        print(f"Predicted eps_linf: {pred_report['eps_linf_max_pixels']}")
        print(f"Predicted eps_l2_max_pixels: {pred_report['eps_l2_max_pixels']}")

        x_advs.append(x_adv)

        wts_and_bs, state_dicts = builder.build_wts_and_bs_from_img(x_adv)
        x_recon_imgs = builder.build_img_from_wts_and_bs(wts_and_bs)

        for j, state_dict in enumerate(state_dicts):
            torch.save(state_dict, os.path.join(inr_adv_out_dir, f"inr_adv_{eps_pixel_scaled}_{offset + j}.pt"))
        offset += len(state_dicts)

        if i % 100 == 0:
            fig, axes = plt.subplots(4, 2, figsize=(6, 4 * 2))
            x_img = (x.permute(0, 2, 3, 1).detach().cpu().numpy() + 1) / 2
            for j in range(4):
                axes[j, 0].imshow(x_img[j])
                axes[j, 1].imshow(x_recon_imgs[j].detach().cpu().numpy())

                axes[j, 0].set_title(f"Original")
                axes[j, 1].set_title(f"Gaussian Perturbed (eps={float(eps_pixel_scaled / 2)})")
                axes[j, 0].axis("off"), axes[j, 1].axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(base_path, "attacks", "plots", "gaussian", dataset_name, f"({eps_pixel_scaled})_{i}.png"))
            plt.close(fig)


        report, _, _ = assert_within_eps(x, x_adv, eps_l2, norm='l2')
        print(report)

    x_advs = torch.cat(x_advs, dim=0).to(device)
    # inr_advs = torch.stack(inr_advs, dim=0).to(device)
    
    torch.save(x_advs, os.path.join(x_adv_out_dir, f"x_adv_{eps_pixel_scaled}.pt"))

    return x_adv_out_dir, inr_adv_out_dir, f"inr_adv_{eps_pixel_scaled}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="mnist")
    parser.add_argument("--base_path", type=str, default="/mnt/data0/jayoung/INR-Robustness")
    # parser.add_argument("--sigma_pixel", type=float, default=8.0/255.0, help="Gaussian noise std in pixel space [0,1]")
    # parser.add_argument("--steps", type=int, default=20, help="Number of steps")
    args = parser.parse_args()
    main(args.dataset_name, base_path=args.base_path)