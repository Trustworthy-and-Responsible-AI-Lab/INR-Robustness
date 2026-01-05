

import os
import math
import torch
import argparse
from tqdm import tqdm
from matplotlib import pyplot as plt

from ..utils import load_data, BatchedINRBuilder, assert_within_eps
from .train_transfer_model.resnet import ResNet18
# from .._PGDs import PGD
from attacks.torchattacks.attacks.pgd import PGD
from attacks.torchattacks.attacks.pgdl1 import PGDL1
from attacks.torchattacks.attacks.pgdl2 import PGDL2



def main(data_name: str, 
        eps_pixel: float, 
        steps: int,
        norm: str,
        hidden_features: int = 32,
        hidden_layers: int = 1,
        first_omega_0: float = 30.,
        hidden_omega_0: float = 30.,
        transfer_model: torch.nn.Module = None,
        out_dir: str = None,
        base_path: str = None,
        plot_path: str = None
        ):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, testloader = load_data(data_name, data_path=os.path.join(base_path, "raw"))
    
    # eps_pixel_scaled = (eps_pixel * 2) # for [-1, 1]
    gamma = 2 * eps_pixel / steps
    PGD_MAP = {"linf": PGD,
               "l2": PGDL2,
               "l1": PGDL1}



    if transfer_model is None:
        transfernet = ResNet18(in_c=3 if data_name == "cifar" else 1).to(device)
        tn_ckpt = torch.load(os.path.join(base_path, "attacks", "transfer", data_name, f"{data_name}.pth"), map_location="cpu", weights_only=False)["net"]
        tn_ckpt = {k.replace("module.", ""): v for k, v in tn_ckpt.items()}
        transfernet.load_state_dict(tn_ckpt)
    else:
        transfernet = transfer_model.to(device)
    transfernet.eval()
    print(f"Make transfer perturbed samples with with inr config: {hidden_features=} {hidden_layers=} {first_omega_0=} {hidden_omega_0=} for {data_name=} with {norm=} norm, {eps_pixel=} eps, {steps=} steps")
    attack = PGD_MAP[norm](model=transfernet, 
                eps=eps_pixel, 
                alpha=gamma,
                steps=steps,
                img_scale=[-1, 1]
                )
    
    sidelen = 32 if data_name == 'cifar' else 28
    c_out = 3 if data_name == 'cifar' else 1
    # loss_fn = torch.nn.CrossEntropyLoss()
    builder = BatchedINRBuilder(
                                sidelen=sidelen, 
                                hidden_features=hidden_features, 
                                hidden_layers=hidden_layers, 
                                first_omega_0=first_omega_0, 
                                hidden_omega_0=hidden_omega_0,
                                c_out=c_out, 
                                steps=5000, 
                                lr=5e-4, 
                                amp=True, 
                                device=device)
    x_advs = []
    offset = 0
    for i, (x, y) in tqdm(enumerate(testloader)):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.enable_grad():
            x_adv = attack(x, y)
            x_advs.append(x_adv)
            report, stats, arrays = assert_within_eps(x, x_adv, eps_pixel, norm=norm)
            print("projection check:", report)

        wts_and_bs, state_dicts = builder.build_wts_and_bs_from_img(x_adv)

        for j, state_dict in enumerate(state_dicts):
            torch.save(state_dict, os.path.join(out_dir, f"inr_adv_{offset + j}.pt"))
        offset += len(state_dicts)

        if i % 100 == 0:
            x_recon_imgs = builder.build_img_from_wts_and_bs(wts_and_bs)
            fig, axes = plt.subplots(4, 2, figsize=(6, 4 * 2))
            x_img = (x.permute(0, 2, 3, 1).detach().cpu().numpy() + 1) / 2
            for j in range(4):
                axes[j, 0].imshow(x_img[j])
                axes[j, 1].imshow(x_recon_imgs[j].detach().cpu().numpy())

                axes[j, 0].set_title(f"Original")
                axes[j, 1].set_title("Transfer Perturbed")
                axes[j, 0].axis("off"), axes[j, 1].axis("off")
            plt.tight_layout()
            plt.savefig(f"{plot_path}/make_transfer_perturbed_samples_{data_name}_with_eps({eps_pixel})_{i}.png")
            plt.close(fig)

        report, _, _ = assert_within_eps(x, x_adv, eps_pixel, norm=norm)
        print(report)
        

    x_advs = torch.cat(x_advs, dim=0).to(device)
    # inr_advs = torch.cat(inr_advs, dim=0).to(device)

    torch.save(x_advs, os.path.join(out_dir, f"x_adv.pt"))

    return out_dir, out_dir, f"inr_adv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", type=str, default="cifar")
    parser.add_argument("--eps_pixel", type=float, default=0.03)
    parser.add_argument("--base_path", type=str, default="/mnt/data0/jayoung/INR-Robustness")
    # parser.add_argument("--sigma_pixel", type=float, default=8.0/255.0, help="Gaussian noise std in pixel space [0,1]")
    # parser.add_argument("--steps", type=int, default=20, help="Number of steps")
    args = parser.parse_args()
    # eps_pixel = 0.3 if args.data_name == "mnist" else 0.03
    main(args.data_name, args.eps_pixel, args.base_path)
