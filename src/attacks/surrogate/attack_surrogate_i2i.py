import os

import math
import torch
import argparse
from typing import Optional

from torch import nn
from utils.wandb_manager import WandbManager
from utils.path_config import PathConfig
from tqdm import tqdm
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader

from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures
from ..gaussian_perturb.make_gaussian_perturbed_samples import assert_within_eps
from attacks.torchattacks.attacks.pgd import PGD
from attacks.torchattacks.attacks.pgdl1 import PGDL1
from attacks.torchattacks.attacks.pgdl2 import PGDL2

from attacks.utils import BatchedINRBuilder, DEFAULT_EPS
from .train_surrogate_i2i import I2IMLP, get_inr_param_count_from_shapes, unflatten_to_wsfeat


class I2ISurrogateAttack(nn.Module):
    def __init__(self, surrogate, victim, weight_shapes, bias_shapes):
        super().__init__()
        self.surrogate = surrogate
        self.victim = victim
        self.weight_shapes = weight_shapes
        self.bias_shapes = bias_shapes

    def forward(self, imgs, return_wsfeat=False):
        batch_size = imgs.shape[0]

        # Image -> flattened INR weights
        flat_imgs = imgs.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)
        pred_inr_flat = self.surrogate(flat_imgs)

        # Unflatten to WeightSpaceFeatures
        wsfeat = unflatten_to_wsfeat(
            pred_inr_flat,
            self.weight_shapes,
            self.bias_shapes,
            device=imgs.device
        )

        # INR weights -> Logits via VictimWrapper
        logits = self.victim(wsfeat)

        if return_wsfeat:
            return logits, wsfeat
        return logits


def main(surrogate=None,
         surrogate_path=None,
         dataset_name=None,
         victim=None,
         type=None,
         device='cuda',
         wandb_manager: Optional[WandbManager] = None,
         base_path=None,
         denoiser=None,
         defense_mode=None,
         **kwargs,
         ):
    """
    Run i2i surrogate attack (i2i-fd or i2i-naive).

    Defense parameters:
        denoiser: Optional DiffusionDenoiser for defense
        defense_mode: 'denoise_only', 'refit', or 'surrogate'
            - denoise_only: Uses surrogate on denoised image (fast)
            - refit: Refits INR from denoised image (slow but accurate)
            - surrogate: Same as denoise_only for this attack
    """
    # Extract optional INR config from kwargs
    siren_path = kwargs.pop("siren_path", None)
    inr_config = kwargs.pop("inr_config", None)
    inr_hidden_layers = kwargs.pop("inr_hidden_layers", 1)
    inr_hidden_features = kwargs.pop("inr_hidden_features", 32)
    inr_first_omega_0 = kwargs.pop("inr_first_omega_0", 30.0)


    # Victim model must be passed from run_attacks.py
    if victim is None:
        raise ValueError("victim must be provided. Load victim model in run_attacks.py and pass it here.")
    victim.eval()

    # Determine siren_path using PathConfig
    if siren_path is None:
        path_config = PathConfig(base_path=base_path)
        siren_path = path_config.get_siren_dir(dataset=dataset_name, inr_config=inr_config)
    print(f"Using SIREN path: {siren_path}")
    print(f"INR architecture: depth={inr_hidden_layers}, width={inr_hidden_features}, scale={inr_first_omega_0}")

    # Dataset configuration
    data_path = os.path.join(base_path, "raw")
    split_points = {"mnist": [55000, 60000], "fashion": [55000, 60000], "cifar": [45000, 50000]}
    dataset_split_points = split_points.get(dataset_name, [55000, 60000])

    from basemodels.utils.nfn.data_utils import SirenAndOriginalDataset
    testset = SirenAndOriginalDataset(
        siren_path=siren_path,
        siren_prefix="randinit_smaller",
        data_path=data_path,
        split="test",
        split_points=dataset_split_points,
    )
    testloader = DataLoader(testset, batch_size=64, shuffle=False, num_workers=4, drop_last=False)

    sample_batch = next(iter(testloader))
    sample_wsfeat = WeightSpaceFeatures(*sample_batch[0]).to("cpu")
    weight_shapes = [tuple(w.shape[1:]) for w in sample_wsfeat.weights]
    bias_shapes = [tuple(b.shape[1:]) for b in sample_wsfeat.biases]

    # Debug: Print shapes and config
    # print(f"[DEBUG attack_surrogate_i2i] weight_shapes: {weight_shapes}")
    # print(f"[DEBUG attack_surrogate_i2i] bias_shapes: {bias_shapes}")
    # print(f"[DEBUG attack_surrogate_i2i] inr_config: {inr_config}")
    # print(f"[DEBUG attack_surrogate_i2i] victim type: {type(victim)}")
    # if hasattr(victim, 'hidden_dim'):
    #     print(f"[DEBUG attack_surrogate_i2i] victim.hidden_dim: {victim.hidden_dim}")

    c_out = 3 if dataset_name == "cifar" else 1
    size = 32 if dataset_name == "cifar" else 28
    total_params = get_inr_param_count_from_shapes(weight_shapes, bias_shapes)

    if surrogate is None:
        surrogate = I2IMLP(
            in_features=c_out * size * size,
            out_features=total_params,
            hidden_features=512,
            hidden_layers=3,
        ).cuda()
        surrogate.load_state_dict(torch.load(surrogate_path, weights_only=False))
    surrogate.eval()

    # PGD attack parameters
    eps = kwargs.get("eps", DEFAULT_EPS[dataset_name])
    steps = kwargs.get("steps", 20)
    norm = kwargs.get("norm", "linf")

    eps_scaled = eps * 2  # for [-1, 1] range


    if norm == 'l2':
        eps = math.sqrt(size * size * c_out) * eps_scaled
    elif norm == 'l1':
        eps = size * size * c_out * eps_scaled
    elif norm == 'linf':
        eps = eps_scaled

    gamma = 2 * eps / steps
    PGD_MAP = {"linf": PGD,
               "l2": PGDL2,
               "l1": PGDL1}

    clean_correct, clean_total, adv_correct, adv_total = 0, 0, 0, 0

    # Create attack model using VictimWrapper (passed from run_attacks.py)
    model = I2ISurrogateAttack(surrogate, victim, weight_shapes, bias_shapes)

    # Create PGD attack
    attack = PGD_MAP[norm](model=model,
                eps=eps,
                alpha=gamma,
                steps=steps,
                img_scale=[-1, 1]
                )

    # For visualization
    builder = BatchedINRBuilder(
        sidelen=size,
        hidden_features=inr_hidden_features,
        hidden_layers=inr_hidden_layers,
        first_omega_0=inr_first_omega_0,
        hidden_omega_0=inr_first_omega_0,
        c_out=c_out,
        steps=5000,
        lr=5e-4,
        amp=True,
        device=device,
    )
    # Defense info
    if denoiser is not None:
        print(f"Defense enabled: mode={defense_mode}")

    print(f"PGD attack initialized with eps={eps}, alpha={gamma}, steps={steps}, norm={norm}")

    for i, (inrs, imgs, labels) in tqdm(enumerate(testloader)):
        with torch.no_grad():
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # PGD attack
            with torch.enable_grad():
                adv_imgs = attack(imgs, labels)

            report, stats, arrays = assert_within_eps(imgs, adv_imgs, eps, norm=norm)
            print("projection check:", report)

            # Clean accuracy
            clean_logits, clean_wsfeat = model(imgs, return_wsfeat=True)
            clean_pred = clean_logits.argmax(dim=1)
            clean_correct += (clean_pred == labels).sum().item()
            clean_total += labels.numel()

            # Adversarial accuracy - apply defense if denoiser is provided
            if denoiser is not None:
                adv_imgs_defended = denoiser(adv_imgs)
                if defense_mode == "refit":
                    # Refit mode: fit proper SIRENs from denoised image (slow but accurate)
                    wts_and_bs_refit, _ = builder.build_wts_and_bs_from_img(adv_imgs_defended)
                    adv_wsfeat = WeightSpaceFeatures(*wts_and_bs_refit).to(device)
                    adv_logits = victim(adv_wsfeat)
                else:
                    # denoise_only mode: use surrogate to quickly generate INR weights
                    adv_logits, adv_wsfeat = model(adv_imgs_defended, return_wsfeat=True)
            else:
                adv_logits, adv_wsfeat = model(adv_imgs, return_wsfeat=True)
            adv_pred = adv_logits.argmax(dim=1)
            adv_correct += (adv_pred == labels).sum().item()
            adv_total += labels.numel()

        # Visualization every 10 batches
        if i % 10 == 1:
            # Add column for denoised image if denoiser is available
            n_cols = 5 if denoiser is not None else 4
            fig, axes = plt.subplots(4, n_cols, figsize=(3 * n_cols, 12))
            for j in range(4):
                # Original image
                x_img = torch.permute(imgs[j], (1, 2, 0)).detach().cpu()
                x_img = (x_img + 1.0) / 2.0
                x_img = x_img.clamp(0, 1).numpy()

                # Adversarial image
                x_adv_img = torch.permute(adv_imgs[j], (1, 2, 0)).detach().cpu()
                x_adv_img = (x_adv_img + 1.0) / 2.0
                x_adv_img = x_adv_img.clamp(0, 1).numpy()

                # Clean INR reconstruction
                clean_recon = builder.build_img_from_wts_and_bs(clean_wsfeat, if_wsfeat=True)
                clean_recon_img = clean_recon[j].detach().cpu().numpy()

                # Adversarial INR reconstruction
                adv_recon = builder.build_img_from_wts_and_bs(adv_wsfeat, if_wsfeat=True)
                adv_recon_img = adv_recon[j].detach().cpu().numpy()

                axes[j, 0].imshow(x_img)
                axes[j, 0].set_title("Clean Image")
                axes[j, 0].axis("off")

                axes[j, 1].imshow(x_adv_img)
                axes[j, 1].set_title("Adversarial Image")
                axes[j, 1].axis("off")

                axes[j, 2].imshow(clean_recon_img)
                axes[j, 2].set_title("Clean INR Recon")
                axes[j, 2].axis("off")

                axes[j, 3].imshow(adv_recon_img)
                axes[j, 3].set_title("Adv INR Recon")
                axes[j, 3].axis("off")

                # Denoised image if denoiser is available
                if denoiser is not None:
                    x_denoised = torch.permute(adv_imgs_defended[j], (1, 2, 0)).detach().cpu()
                    x_denoised = (x_denoised + 1.0) / 2.0
                    x_denoised = x_denoised.clamp(0, 1).numpy()
                    axes[j, 4].imshow(x_denoised)
                    axes[j, 4].set_title("Denoised Image")
                    axes[j, 4].axis("off")

            plt.tight_layout()
            exp_plot_path = kwargs.get("exp_plot_path", ".")
            os.makedirs(exp_plot_path, exist_ok=True)
            plt.savefig(os.path.join(exp_plot_path, f"i2i_attack_{dataset_name}_{i}.png"))
            if wandb_manager and wandb_manager.is_active:
                wandb_manager.log_image("images", plt)
            plt.close(fig)

        if wandb_manager and wandb_manager.is_active:
            wandb_manager.log({
                "batch_clean_acc": clean_correct / max(clean_total, 1),
                "batch_adv_acc": adv_correct / max(adv_total, 1)
            })
        print(
            f"BATCH {i} | Clean acc: {clean_correct / max(clean_total, 1):.4f} | "
            f"Adv acc: {adv_correct / max(adv_total, 1):.4f} ({adv_correct})"
        )

    final_clean_acc = clean_correct / max(clean_total, 1)
    final_adv_acc = adv_correct / max(adv_total, 1)

    if wandb_manager and wandb_manager.is_active:
        wandb_manager.log_summary({
            "final_clean_acc": final_clean_acc,
            "final_adv_acc": final_adv_acc
        })

    print(
        f"i2i-{type} surrogate attack — Dataset={dataset_name} | "
        f"Clean acc: {final_clean_acc:.4f} | Adv acc: {final_adv_acc:.4f} ({adv_correct})"
    )

    return {
        "clean_acc": final_clean_acc,
        "adv_acc": final_adv_acc,
        "total": adv_total
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="mnist")
    parser.add_argument("--surrogate_name", type=str, default=None)
    parser.add_argument("--victim_model", type=str, default='nft', choices=['nft', 'nfn'])
    parser.add_argument("--type", type=str, default='FD', choices=['FD', 'Naive'])
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--base_path", type=str, default=None, help="Base path for data and checkpoints")
    args = parser.parse_args()

    # Initialize wandb manager for standalone execution (project defaults to INR-Robustness-exp)
    wandb_manager = WandbManager(enabled=args.wandb)
    if args.wandb:
        run_name = wandb_manager.generate_run_name(
            dataset=args.dataset_name,
            model=args.victim_model,
            attack_type=f"i2i_{args.type}_attack",
        )
        wandb_manager.init_run(
            name=run_name,
            group=f"i2i_{args.type}_attack_{args.dataset_name}",
            tags=wandb_manager.generate_tags(
                dataset=args.dataset_name,
                model=args.victim_model,
                attack_type=f"i2i_{args.type}",
            ),
            config=dict(
                dataset=args.dataset_name,
                surrogate_name=args.surrogate_name,
                victim_model=args.victim_model,
                type=args.type,
            ),
            job_type="attack",
        )

    path_config = PathConfig(base_path=args.base_path)
    attack_type = f"i2i-{args.type.lower()}"
    surrogate_path = path_config.get_attack_checkpoint_path(
        attack_type=attack_type,
        dataset=args.dataset_name,
        victim_model=args.victim_model,
    )

    try:
        main(
            surrogate_path=surrogate_path,
            dataset_name=args.dataset_name,
            victim_model=args.victim_model,
            type=args.type,
            device=device,
            wandb_manager=wandb_manager,
        )
    except KeyboardInterrupt:
        print("Evaluation interrupted by user (KeyboardInterrupt). Cleaning up wandb run...", flush=True)
    finally:
        wandb_manager.finish_run()
