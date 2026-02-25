"""Adversarial asset generation and management."""

import os
import glob
import math
from typing import Any, Optional, Tuple

from attacks.utils import get_dataset_params

# makers / runners we will reuse
from attacks.run_attacks import DEFAULT_EPS
from attacks.gaussian_perturb.make_gaussian_perturbed_samples import main as make_gaussian
from attacks.transfer.train_transfer_model.main import main as train_transfer_model
from attacks.transfer.make_transfer_perturbed_samples import main as make_transfer


def dir_has_files(path: str, prefix: Optional[str] = None) -> bool:
    """Check whether *path* contains at least one file (optionally filtered by prefix).

    Args:
        path: Directory path to inspect.
        prefix: If given, only count ``*.pt`` files whose name starts with *prefix*.

    Returns:
        ``True`` when at least one matching file exists, ``False`` otherwise.
    """
    if not os.path.isdir(path):
        return False
    if prefix is None:
        return len([p for p in os.listdir(path) if os.path.isfile(os.path.join(path, p))]) > 0
    pattern = os.path.join(path, f"{prefix}*.pt")
    return len(glob.glob(pattern)) > 0


def ensure_adv_assets(
    variant: str,
    dataset_name: str,
    *,
    base_path: str,
    path_config,
    inr_config,
    **kwargs: Any,
) -> Tuple[str, str, str]:

    inr_suffix = f"/inr_d{inr_config.depth}_w{inr_config.width}_s{inr_config.scale}"

    if variant == "gaussian":
        # See make_gaussian_perturbed_samples.py
        eps_pixel = kwargs.get('eps', DEFAULT_EPS[dataset_name])
        steps = kwargs.get('steps', 20)
        norm = kwargs.get('norm', 'linf')

        eps_pixel_scaled = eps_pixel * 2.0

        if eps_pixel != DEFAULT_EPS[dataset_name] or steps != 20 or norm != 'linf':  # attack ablation
            x_adv_dir = os.path.join(base_path, "attacks", "gaussian", dataset_name + inr_suffix, f"eps_{eps_pixel}_steps_{steps}_norm_{norm}")
            inr_adv_dir = x_adv_dir
            x_adv_path = os.path.join(x_adv_dir, f"x_adv.pt")
            inr_adv_prefix = f"inr_adv"

        else:
            x_adv_dir = os.path.join(base_path, "attacks", "gaussian", dataset_name + inr_suffix)
            inr_adv_dir = x_adv_dir
            x_adv_path = os.path.join(x_adv_dir, f"x_adv_{eps_pixel_scaled}.pt")
            inr_adv_prefix = f"inr_adv_{eps_pixel_scaled}"

        need_make = not (os.path.exists(x_adv_path) and dir_has_files(inr_adv_dir, prefix=inr_adv_prefix))
        if need_make:
            os.makedirs(inr_adv_dir, exist_ok=True)
            x_adv_dir, inr_adv_dir, inr_adv_prefix = make_gaussian(
                dataset_name,
                hidden_features=hidden_features,
                hidden_layers=hidden_layers,
                first_omega_0=first_omega_0,
                hidden_omega_0=hidden_omega_0,
                out_dir=inr_adv_dir,
                base_path=base_path,
            )
            # Update x_adv_path from the returned directory and prefix
            x_adv_path = os.path.join(x_adv_dir, inr_adv_prefix.replace("inr_adv_", "x_adv_") + ".pt")

    if variant == "transfer":
        orig_eps_pixel = 0.3 if dataset_name == "mnist" else 0.03
        eps_pixel = kwargs.get('eps', orig_eps_pixel)
        steps = kwargs.get('steps', 20)
        norm = kwargs.get('norm', 'linf')

        eps_pixel_scaled = eps_pixel * 2.0  # because input image is scaled to [-1, 1]

        transfer_dir = os.path.join(base_path, "attacks", "transfer", dataset_name)
        inr_adv_dir = transfer_dir  # files are named inr_adv_{eps_scaled}_{idx}.pt

        if eps_pixel != orig_eps_pixel or steps != 20 or norm != 'linf':  # attack ablation
            dparams = get_dataset_params(dataset_name)
            sidelen = dparams["sidelen"]
            c_out = dparams["c_out"]
            if norm == 'l2':
                eps_pixel = math.sqrt(sidelen * sidelen * c_out) * eps_pixel_scaled
            elif norm == 'l1':
                eps_pixel = sidelen * sidelen * c_out * eps_pixel_scaled
            elif norm == 'linf':
                eps_pixel = eps_pixel_scaled
            x_adv_dir = os.path.join(transfer_dir, f"eps_{eps_pixel}_steps_{steps}_norm_{norm}")
            x_adv_name = f"x_adv.pt"
            inr_adv_prefix = f"inr_adv"
        else:
            x_adv_dir = transfer_dir
            x_adv_name = f"x_adv_{eps_pixel_scaled}.pt"
            inr_adv_prefix = f"inr_adv_{eps_pixel_scaled}"

        need_train = not os.path.exists(transfer_dir)
        need_make = not (
            os.path.exists(x_adv_dir)
            and dir_has_files(x_adv_dir, prefix=inr_adv_prefix)
        )
        os.makedirs(x_adv_dir, exist_ok=True)
        os.makedirs(transfer_dir, exist_ok=True)
        transfer_model = train_transfer_model(dataset_name, base_path=base_path, need_train=need_train)
        if need_make:
            x_adv_dir, inr_adv_dir, inr_adv_prefix = make_transfer(dataset_name,
                                                                     eps_pixel,
                                                                     steps,
                                                                     norm,
                                                                     hidden_features=hidden_features,
                                                                     hidden_layers=hidden_layers,
                                                                     first_omega_0=first_omega_0,
                                                                     hidden_omega_0=hidden_omega_0,
                                                                     transfer_model=transfer_model,
                                                                     out_dir=x_adv_dir,
                                                                     base_path=base_path
                                                                     )
            # Update x_adv_path from the returned directory and prefix
        x_adv_path = os.path.join(x_adv_dir, inr_adv_prefix.replace("inr_adv", "x_adv") + ".pt")

    return x_adv_path, x_adv_dir, inr_adv_prefix
