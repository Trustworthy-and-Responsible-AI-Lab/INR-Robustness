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

from ..gaussian_perturb.make_gaussian_perturbed_samples import assert_within_eps
from attacks.torchattacks.attacks.pgd import PGD
from attacks.torchattacks.attacks.pgdl1 import PGDL1
from attacks.torchattacks.attacks.pgdl2 import PGDL2
from attacks.utils import BatchedINRBuilder, DEFAULT_EPS
from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures

# For our surrogate, we will use a simple MLP
class MLP(nn.Module):
    def __init__(self, in_features, out_features, hidden_features, hidden_layers):
        super(MLP, self).__init__()
        self.net = []
        self.net.append(nn.Linear(in_features, hidden_features))
        self.net.append(nn.ReLU())
        for i in range(hidden_layers):
            self.net.append(nn.Linear(hidden_features, hidden_features))
            self.net.append(nn.ReLU())
        self.net.append(nn.Linear(hidden_features, out_features))
        self.net = nn.Sequential(*self.net)

    def forward(self, x):
        return self.net(x)


class surrogate_attack(nn.Module):
    """
    Surrogate attack model that wraps a surrogate (image -> embedding)
    and a victim classifier (embedding -> logits).

    Supports both NFT and INR2Vec victim models via VictimWrapper.
    """
    def __init__(self, surrogate, victim):
        super(surrogate_attack, self).__init__()
        self.surrogate = surrogate
        self.victim = victim

    def forward(self, imgs):
        batch_size = imgs.shape[0]

        # Flattened input for surrogate MLP (HWC -> flat)
        flat_imgs = imgs.permute(0, 2, 3, 1).contiguous()
        flat_imgs = flat_imgs.view(batch_size, -1)

        # Get flat embeddings from surrogate
        embs = self.surrogate(flat_imgs)  # (B, embedding_dim)

        # Use VictimWrapper's classify_embedding for model-agnostic classification
        return self.victim.classify_embedding(embs)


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
    Run i2e surrogate attack (i2e-fd or i2e-naive).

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
    embedding_path = kwargs.pop("embedding_path", None)

    supported_victims = ['nft']

    if siren_path is not None:
        path_config = PathConfig(base_path=base_path)
        siren_path = path_config.get_siren_dir(dataset=dataset_name, inr_config=inr_config)
    
    print(f"Using SIREN path: {siren_path}")
    print(f"INR architecture: depth={inr_hidden_layers}, width={inr_hidden_features}, scale={inr_first_omega_0}")

    # Dataset configuration
    data_path = os.path.join(base_path, "raw")
    split_points = {"mnist": [55000, 60000], "fashion": [55000, 60000], "cifar": [45000, 50000]}
    dataset_split_points = split_points.get(dataset_name, [55000, 60000])

    from basemodels.utils.nfn.data_utils import SirenOriginalAndEmbeddingDataset
    testset = SirenOriginalAndEmbeddingDataset(
        siren_path=siren_path,
        siren_prefix="randinit_smaller",
        data_path=data_path,
        embedding_path=embedding_path,
        split="test",
        split_points=dataset_split_points,
    )
    # trainloader = DataLoader(trainset, batch_size=256, shuffle=False, num_workers=8, drop_last=False)
    # valloader = DataLoader(valset, batch_size=256, shuffle=False, num_workers=8, drop_last=False)
    testloader = DataLoader(testset, batch_size=64, shuffle=False, num_workers=4, drop_last=False)

    c_out = 3 if dataset_name == "cifar" else 1
    size = 32 if dataset_name == "cifar" else 28

    # Use VictimWrapper's get_embedding_dim() for model-agnostic embedding size
    embedding_dim = victim.get_embedding_dim()
    print(f"Embedding dimension: {embedding_dim}")

    if surrogate is None:
        surrogate = MLP(in_features=c_out * size * size,
                        out_features=embedding_dim,
                        hidden_features=512,
                        hidden_layers=3).cuda()
        surrogate.load_state_dict(torch.load(surrogate_path, weights_only=False))
    surrogate.eval()

    eps = kwargs.get("eps", DEFAULT_EPS[dataset_name])
    steps = kwargs.get("steps", 20)
    norm = kwargs.get("norm", "linf")
    PGD_MAP = {"linf": PGD,
               "l2": PGDL2,
               "l1": PGDL1}
    eps_scaled = eps * 2

    if norm == 'l2':
        eps = math.sqrt(size * size * c_out) * eps_scaled
    elif norm == 'l1':
        eps = size * size * c_out * eps_scaled
    elif norm == 'linf':
        eps = eps_scaled

    gamma = 2 * eps / steps

    clean_correct, clean_total, adv_correct, adv_total = 0, 0, 0, 0
    sidelen = 32 if dataset_name == 'cifar' else 28
    c_out = 3 if dataset_name == 'cifar' else 1

    # Create builder for refit mode (fits proper SIRENs from images)
    builder = BatchedINRBuilder(
        sidelen=sidelen,
        hidden_features=inr_hidden_features,
        hidden_layers=inr_hidden_layers,
        first_omega_0=inr_first_omega_0,
        hidden_omega_0=inr_first_omega_0,
        c_out=c_out,
        steps=1000,  # Fewer steps for faster refit during defense
        lr=5e-4,
        amp=True,
        device=device,
    )

    # Use new surrogate_attack that works with VictimWrapper
    model = surrogate_attack(surrogate, victim)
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
    for i, (inrs, imgs, embs, labels) in tqdm(enumerate(testloader)): # params, img, embedding, data_label

        with torch.no_grad():
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            embs = embs.to(device, non_blocking=True)

            with torch.enable_grad():
                adv_imgs = attack(imgs, labels)
            report, stats, arrays = assert_within_eps(imgs, adv_imgs, eps, norm=norm)
            print("projection check:", report)

            # pred_eps_linf = infer_eps_linf(imgs, adv_imgs, input_scale='-1,1')['eps_linf_max_pixels']
            # print(f"Predicted eps_linf: {pred_eps_linf}")
            # wandb.log({"pred_eps_linf": pred_eps_linf})

            clean_logits = model(imgs)
            clean_pred = clean_logits.argmax(dim=1)
            clean_correct += (clean_pred == labels).sum().item()
            clean_total += labels.numel()

            # Adversarial accuracy - apply defense if denoiser is provided
            if denoiser is not None:
                adv_imgs_defended = denoiser(adv_imgs)
                if defense_mode == "refit":
                    # Refit mode: fit proper SIRENs from denoised image, then encode and classify
                    wts_and_bs_refit, _ = builder.build_wts_and_bs_from_img(adv_imgs_defended)
                    adv_wsfeat = WeightSpaceFeatures(*wts_and_bs_refit).to(device)
                    # Use victim's encode + classify_embedding for proper pipeline
                    adv_emb = victim.encode(adv_wsfeat)
                    adv_logits = victim.classify_embedding(adv_emb)
                else:
                    # denoise_only mode: use surrogate to quickly predict embeddings
                    adv_logits = model(adv_imgs_defended)
            else:
                adv_logits = model(adv_imgs)
            adv_pred = adv_logits.argmax(dim=1)
            adv_correct += (adv_pred == labels).sum().item()
            adv_total += labels.numel()

        if i % 10 == 1:
            # Add column for denoised image if denoiser is available
            n_cols = 3 if denoiser is not None else 2
            fig, axes = plt.subplots(4, n_cols, figsize=(3 * n_cols, 4 * 2))
            for j in range(4):
                x_img = torch.permute(imgs[j], (1, 2, 0)).detach().cpu()
                x_img = (x_img + 1.0) / 2.0
                x_img = x_img.clamp(0, 1).numpy()

                x_adv_img = torch.permute(adv_imgs[j], (1, 2, 0)).detach().cpu()
                x_adv_img = (x_adv_img + 1.0) / 2.0
                x_adv_img = x_adv_img.clamp(0, 1).numpy()

                axes[j, 0].imshow(x_img)
                axes[j, 0].set_title("Clean Original")
                axes[j, 0].axis("off")

                axes[j, 1].imshow(x_adv_img)
                axes[j, 1].set_title("Perturbed Original")
                axes[j, 1].axis("off")

                # Denoised image if denoiser is available
                if denoiser is not None:
                    x_denoised = torch.permute(adv_imgs_defended[j], (1, 2, 0)).detach().cpu()
                    x_denoised = (x_denoised + 1.0) / 2.0
                    x_denoised = x_denoised.clamp(0, 1).numpy()
                    axes[j, 2].imshow(x_denoised)
                    axes[j, 2].set_title("Denoised Image")
                    axes[j, 2].axis("off")

            plt.tight_layout()
            exp_plot_path = kwargs.get("exp_plot_path", ".")
            os.makedirs(exp_plot_path, exist_ok=True)
            plt.savefig(os.path.join(exp_plot_path, f"surrogate_attack_{dataset_name}_{i}.png"))
            if wandb_manager and wandb_manager.is_active:
                wandb_manager.log_image("images", plt)
            plt.close(fig)


        if wandb_manager and wandb_manager.is_active:
            wandb_manager.log({"batch_clean_acc": clean_correct / max(clean_total,1), "batch_adv_acc": adv_correct / max(adv_total,1)})
        print(f"BATCH {i} | Clean acc: {clean_correct / max(clean_total,1):.4f} | Adv acc: {adv_correct / max(adv_total,1):.4f} ({adv_correct})")

    final_clean_acc = clean_correct / max(clean_total, 1)
    final_adv_acc = adv_correct / max(adv_total, 1)

    if wandb_manager and wandb_manager.is_active:
        wandb_manager.log_summary({"final_clean_acc": final_clean_acc, "final_adv_acc": final_adv_acc})
    print(f"{type} surrogate attack — Dataset={dataset_name} | Clean acc: {final_clean_acc:.4f} | Adv acc: {final_adv_acc:.4f} ({adv_correct})")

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
    parser.add_argument("--type", type=str, default='FD', choices=['FD', 'Naive'])
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--base_path", type=str, default=None, help="Base path for data and checkpoints")
    args = parser.parse_args()

    wandb_manager = WandbManager(enabled=args.wandb)
    if args.wandb:
        run_name = wandb_manager.generate_run_name(
            dataset=args.dataset_name,
            model="nft",
            attack_type=f"i2e_{args.type}_attack",
        )
        wandb_manager.init_run(
            name=run_name,
            group=f"i2e_{args.type}_attack_{args.dataset_name}",
            tags=wandb_manager.generate_tags(
                dataset=args.dataset_name,
                model="nft",
                attack_type=f"i2e_{args.type}",
            ),
            config=dict(
                dataset=args.dataset_name,
                surrogate_name=args.surrogate_name,
                type=args.type,
            ),
            job_type="attack",
        )

    path_config = PathConfig(base_path=args.base_path)
    attack_type = f"i2e-{args.type.lower()}"
    surrogate_path = path_config.get_attack_checkpoint_path(
        attack_type=attack_type,
        dataset=args.dataset_name,
        victim_model="nft",
    )
    try:
        main(
            surrogate_path=surrogate_path,
            dataset_name=args.dataset_name,
            type=args.type,
            device=device,
            wandb_manager=wandb_manager,
        )
    except KeyboardInterrupt:
        print("Evaluation interrupted by user (KeyboardInterrupt). Cleaning up wandb run...", flush=True)
    finally:
        wandb_manager.finish_run()
