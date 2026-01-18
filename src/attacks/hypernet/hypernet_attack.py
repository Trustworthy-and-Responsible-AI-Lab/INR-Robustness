import os
import math
import argparse
from typing import Optional

import torch
from torch import nn
from torch.utils.data import default_collate, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils.wandb_manager import WandbManager
from utils.path_config import PathConfig

from ..utils import BatchedINRBuilder
from attacks.torchattacks.attacks.pgd import PGD
from attacks.torchattacks.attacks.pgdl1 import PGDL1
from attacks.torchattacks.attacks.pgdl2 import PGDL2
from attacks.utils import DEFAULT_EPS

from .train_hypernet.meta_modules import ConvolutionalNeuralProcessImplicit2DHypernet
from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures, state_dict_to_tensors
from ..gaussian_perturb.make_gaussian_perturbed_samples import assert_within_eps

class MLP(nn.Module):
    def __init__(self, in_features, out_features, hidden_features=512, hidden_layers=3):
        super().__init__()
        layers = [nn.Linear(in_features, hidden_features), nn.ReLU()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_features, hidden_features), nn.ReLU()]
        layers += [nn.Linear(hidden_features, out_features)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def convert_to_state_dicts(hypo_params):
    """Convert hypo_params into list of state dicts for individual models"""
    state_dicts = []
    batch_size = next(iter(hypo_params.values())).shape[0]
    
    for i in range(batch_size):
        state_dict = {}
        for key, value in hypo_params.items():
            # Remove batch dimension but KEEP gradient connection (no detach/clone)
            state_dict[key] = value[i]
        state_dicts.append(state_dict)
        
    return state_dicts

class SurrogateClassifier(nn.Module):
    """Image -> Hypernet (INR weights) -> Victim model -> logits.

    This class wraps a hypernet surrogate that generates INR weights from images,
    and a victim model (VictimWrapper) that classifies INR weights.

    Supports all victim model types: NFT, NFN, DWS, ScaleGMN, INR2Vec.
    """
    def __init__(self, surrogate: nn.Module, victim: nn.Module):
        """
        Args:
            surrogate: Hypernet model that generates INR weights from images
            victim: VictimWrapper that classifies INR weights (supports any model type)
        """
        super().__init__()
        self.surrogate = surrogate
        self.victim = victim

    def forward(self, x, return_wts_and_bs=False):
        """
        Forward pass: Image -> INR weights -> Victim model -> logits.

        Args:
            x: Input images (B, C, H, W)
            return_wts_and_bs: If True, also return the generated INR weights

        Returns:
            logits or (logits, wsfeat) if return_wts_and_bs=True
        """
        # Generate INR weights from images using hypernet
        inr, _ = self.surrogate.get_hypo_net_weights({'img_sparse': x})
        hypo_params_state_dicts = convert_to_state_dicts(inr)
        wts_and_bs = [state_dict_to_tensors(sd) for sd in hypo_params_state_dicts]
        wts_and_bs = default_collate(wts_and_bs)
        wsfeat = WeightSpaceFeatures(*wts_and_bs).to(x.device)

        # Use victim wrapper to get logits (handles all model types)
        logits = self.victim(wsfeat)

        if return_wts_and_bs:
            return logits, wsfeat
        else:
            return logits

def main(surrogate=None,
         surrogate_ckpt=None,
         dataset_name=None,
         victim=None,
         device='cuda',
         wandb_manager: Optional[WandbManager] = None,
         base_path=None,
         denoiser=None,
         defense_mode=None,
         **kwargs,
):
    """
    Run hypernet attack (i2i-hypernet).

    This attack generates adversarial images that, when processed by the hypernet,
    produce INR weights that fool the victim classifier. Supports all victim model
    types: NFT, NFN, DWS, ScaleGMN, INR2Vec.

    Args:
        surrogate: Pre-loaded hypernet model (optional, will load from ckpt if None)
        surrogate_ckpt: Path to hypernet checkpoint
        dataset_name: 'mnist', 'fashion', or 'cifar'
        victim: VictimWrapper instance (required) - handles all model architectures
        device: Device to use
        wandb_manager: Optional WandbManager for logging
        base_path: Base path for data

    Additional kwargs for INR ablation studies:
        siren_path: Optional custom siren path
        inr_hidden_layers: Optional INR hidden layers
        inr_hidden_features: Optional INR hidden features
        inr_first_omega_0: Optional INR first omega_0
        inr_config: Optional INRConfig object

    Defense parameters:
        denoiser: Optional DiffusionDenoiser for defense
        defense_mode: 'denoise_only' or 'refit' (refit refits INR after denoising)
    """
    # Extract optional INR config from kwargs
    siren_path = kwargs.pop("siren_path", None)
    inr_config = kwargs.pop("inr_config", None)
    inr_hidden_layers = kwargs.pop("inr_hidden_layers", 1)
    inr_hidden_features = kwargs.pop("inr_hidden_features", 32)
    inr_first_omega_0 = kwargs.pop("inr_first_omega_0", 30.0)
    inr_hidden_omega_0 = kwargs.pop("inr_hidden_omega_0", 30.0)


    # Victim model must be passed from run_attacks.py
    if victim is None:
        raise ValueError("victim must be provided. Load victim model in run_attacks.py and pass it here.")
    victim.eval()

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
    testloader = DataLoader(testset, batch_size=64, shuffle=False, num_workers=8, drop_last=False)

    # surrogate model configuration
    in_ch = 3 if dataset_name == "cifar" else 1
    side = 32 if dataset_name == "cifar" else 28

    if surrogate is None:
        surrogate = ConvolutionalNeuralProcessImplicit2DHypernet(
            in_features=in_ch,
            out_features=in_ch,
            image_resolution=(side, side),
            hidden_features=inr_hidden_features,
            num_hidden_layers=inr_hidden_layers
        ).to(device)

        if surrogate_ckpt and os.path.exists(surrogate_ckpt):
            surrogate.load_state_dict(torch.load(surrogate_ckpt, map_location="cpu", weights_only=False))
            print(f"Loaded surrogate checkpoint from {surrogate_ckpt}")
    surrogate.eval()

    # SurrogateClassifier wraps hypernet and victim (supports all model types)
    model = SurrogateClassifier(surrogate, victim).to(device)

    # evaluation
    clean_correct, adv_correct, total = 0, 0, 0

    eps = kwargs.get("eps", DEFAULT_EPS[dataset_name])
    steps = kwargs.get("steps", 20)
    norm = kwargs.get("norm", "linf")
    PGD_MAP = {"linf": PGD,
               "l2": PGDL2,
               "l1": PGDL1}
        
    # If dataset is normalized differently (e.g., CIFAR), consider adapting eps/clamp accordingly.
    eps_scaled = eps * 2 # for [-1, 1]
    
    if norm == 'l2':
        eps = math.sqrt(side * side * in_ch) * eps_scaled
    elif norm == 'l1':
        eps = side * side * in_ch * eps_scaled
    elif norm == 'linf':
        eps = eps_scaled

    gamma = 2 * eps / steps
    builder = BatchedINRBuilder(
                                sidelen=side, 
                                hidden_features=inr_hidden_features, 
                                hidden_layers=inr_hidden_layers, 
                                first_omega_0=inr_first_omega_0,
                                hidden_omega_0=inr_hidden_omega_0,
                                c_out=in_ch, 
                                steps=5000, 
                                lr=5e-4, 
                                amp=True, 
                                device=device)
    
    attack = PGD_MAP[norm](model=model, 
                            eps=eps, 
                            alpha=gamma,
                            steps=steps,
                            img_scale=[-1, 1]
                            )
    
    # Defense info
    if denoiser is not None:
        print(f"Defense enabled: mode={defense_mode}")

    print(f"PGD attack initialized with eps={eps}, alpha={gamma}, steps={steps}, norm={norm}")
    for i, (inr, x, y) in tqdm(enumerate(testloader)):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits_clean, wsfeats_clean = model(x, return_wts_and_bs=True)
        pred_clean = logits_clean.argmax(dim=1)
        clean_correct += (pred_clean == y).sum().item()

        with torch.enable_grad():
            x_adv = attack(x, y)

        # pred_eps_linf = infer_eps_linf(x, x_adv, input_scale='-1,1')['eps_linf_max_pixels']
        # print(f"Predicted eps_linf: {pred_eps_linf}")
        report, _, _ = assert_within_eps(x, x_adv, eps_scaled, norm=norm)
        print(report)

        # Apply defense if denoiser is provided
        if denoiser is not None:
            with torch.no_grad():
                x_adv_defended = denoiser(x_adv)
            if defense_mode == "refit":
                # Refit mode: fit proper SIRENs from denoised image (slow but accurate)
                # This runs gradient descent to fit INR weights from the denoised image
                wts_and_bs_refit, _ = builder.build_wts_and_bs_from_img(x_adv_defended)
                wsfeats_adv = WeightSpaceFeatures(*wts_and_bs_refit).to(device)
                logits_adv = victim(wsfeats_adv)
            else:
                # denoise_only mode: use surrogate (hypernet) to quickly generate INR weights
                logits_adv, wsfeats_adv = model(x_adv_defended, return_wts_and_bs=True)
        else:
            logits_adv, wsfeats_adv = model(x_adv, return_wts_and_bs=True)
        if i % 10 == 0:
            # builder.visualize_reconstruction(params_adv, x, x_adv, buffers={}, title=f"recon_hyper_perturbed_{dataset_name}_{i})")
            x_adv_img = builder.build_img_from_wts_and_bs(wsfeats_adv, if_wsfeat=True)
            x_img = builder.build_img_from_wts_and_bs(wsfeats_clean, if_wsfeat=True)

            x_raw = (x + 1.0) / 2.0
            # Add denoised image visualization if denoiser is available
            n_cols = 4 if denoiser is not None else 3
            fig, axes = plt.subplots(4, n_cols, figsize=(3 * n_cols, 4 * 2))
            for j in range(4):
                # Get images for this sample
                raw_img = x_raw[j].permute(1, 2, 0).detach().cpu()
                clean_img = torch.tensor(x_img[j].detach().cpu().numpy())
                perturbed_img = torch.tensor(x_adv_img[j].detach().cpu().numpy())

                # Compute PSNR (between raw and reconstructions)
                mse_clean = ((raw_img - clean_img) ** 2).mean()
                mse_perturbed = ((raw_img - perturbed_img) ** 2).mean()
                psnr_clean = 10 * torch.log10(1.0 / mse_clean) if mse_clean > 0 else float('inf')
                psnr_perturbed = 10 * torch.log10(1.0 / mse_perturbed) if mse_perturbed > 0 else float('inf')

                # Raw input image
                axes[j, 0].imshow(raw_img.numpy())
                # Clean reconstruction from hypernet
                axes[j, 1].imshow(clean_img.numpy())
                # Perturbed reconstruction from hypernet
                axes[j, 2].imshow(perturbed_img.numpy())

                axes[j, 0].set_title("Raw Image")
                axes[j, 1].set_title(f"Clean Recon\nPSNR: {psnr_clean:.2f} dB")
                axes[j, 2].set_title(f"Perturbed Recon\nPSNR: {psnr_perturbed:.2f} dB")

                axes[j, 0].axis("off"), axes[j, 1].axis("off"), axes[j, 2].axis("off")

                if denoiser is not None:
                    # Show denoised image
                    x_denoised = (x_adv_defended[j] + 1.0) / 2.0
                    x_denoised = x_denoised.permute(1, 2, 0).clamp(0, 1).detach().cpu().numpy()

                    mse_denoised = ((raw_img - x_denoised) ** 2).mean()
                    psnr_denoised = 10 * torch.log10(1.0 / mse_denoised) if mse_denoised > 0 else float('inf')

                    axes[j, 3].imshow(x_denoised)
                    axes[j, 3].set_title(f"Denoised Image\nPSNR: {psnr_denoised:.2f} dB")
                    axes[j, 3].axis("off")


            plt.tight_layout()
            exp_plot_path = kwargs.get("exp_plot_path", ".")
            os.makedirs(exp_plot_path, exist_ok=True)
            plt.savefig(os.path.join(exp_plot_path, f"hypernet_attack_{dataset_name}_{i}.png"))
            if wandb_manager and wandb_manager.is_active:
                wandb_manager.log_image("images", plt)
            plt.close(fig)

        pred_adv = logits_adv.argmax(dim=1)
        adv_correct += (pred_adv == y).sum().item()

        total += y.numel()

    print(f"Hypernet surrogate — Dataset={dataset_name} | Clean acc: {clean_correct / max(total,1):.4f} | Adv acc: {adv_correct / max(total,1):.4f}")
    return {"clean_acc": clean_correct/ max(total,1), "adv_acc": adv_correct/ max(total,1), "total": total}


if __name__ == "__main__":
    # NOTE: Standalone execution requires loading victim model.
    # For proper usage, run via suite_runner.py or run_attacks.py which handle model loading.
    # This block is for reference/testing only.
    raise NotImplementedError(
        "Standalone execution is not supported. "
        "Use suite_runner.py or run_attacks.py to run hypernet attack, "
        "which properly loads the victim model (VictimWrapper)."
    )

    # This attack is available for all victim model types: NFT, NFN, DWS, ScaleGMN, INR2Vec.