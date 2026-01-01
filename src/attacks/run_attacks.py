import os
import sys
import time
import glob
import yaml
import wandb
import math
from typing import Any, Dict, Optional, Tuple, List
from matplotlib import pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, default_collate
from tqdm import tqdm
from basemodels.nft import TransformerClassifier
from basemodels.utils.nfn.nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures
from basemodels.utils.nfn.siren_utils import get_batch_siren, Siren, SIREN_kwargs
from basemodels.inr2array import AutoEncoder, PerceiverPooling
from basemodels.utils.nfn.models import InvariantNFN
from basemodels.utils.nfn.data_utils import PerturbedDataset, SirenAndOriginalDataset, SirenOriginalAndEmbeddingDataset
from basemodels.utils.dws.nn.models import DWSModelForClassification, MLPModelForClassification
from attacks.utils import BatchedINRBuilder, assert_within_eps, wsfeat_to_dws
from attacks.torchattacks.attacks.pgd import PGD
from attacks.torchattacks.attacks.pgdwsfeat import PGDWSFeat
from utils.wandb_manager import WandbManager
from utils.path_config import PathConfig
from utils.config_utils import load_config
from functools import partial

# makers / runners we will reuse
from attacks.gaussian_perturb.make_gaussian_perturbed_samples import main as make_gaussian
from attacks.transfer.train_transfer_model.main import main as train_transfer_model
from attacks.transfer.make_transfer_perturbed_samples import main as make_transfer

from attacks.mwt_e2e_attack import main as run_end_to_end_attack

from attacks.hypernet.train_hypernet.train_img_neural_process import main as run_train_hypernet
from attacks.hypernet.hypernet_attack import main as run_hypernet_attack

from attacks.surrogate.train_surrogate_i2e import main as run_train_i2e_surrogate
from attacks.surrogate.attack_surrogate_i2e import main as run_i2e_surrogate_attack

from attacks.surrogate.train_surrogate_i2i import main as run_train_i2i_surrogate
from attacks.surrogate.attack_surrogate_i2i import main as run_i2i_surrogate_attack

# ScaleGMN graph conversion utilities
from attacks.scalegmn_utils import ScaleGMNINRWrapper, wsfeat_to_pyg_batch, get_scalegmn_batch_params

# Defense imports
from defences import (
    GaussianDefendedClassifier,
    create_defended_model,
    DiffusionDenoiser,
    DiffusionConfig,
    create_diffusion_defense,
)


# ============================================================
# Source directory path (for accessing config files that are part of source code)
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# GPU Management
# ============================================================
def set_visible_gpus(gpu_ids: List[int]):
    """Set visible GPUs for the current process."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
    print(f"Using GPUs: {gpu_ids}")


# ============================================================
# Training Functions for Base Models
# ============================================================
def train_nfn(dataset_name: str, base_path: str, **kwargs) -> str:
    """
    Train NFN (Neural Functional Networks) classifier.

    Args:
        dataset_name: 'mnist', 'fashion', or 'cifar'
        base_path: Base path for data and checkpoints
        inr_config: Optional INRConfig for ablation studies
        siren_path: Optional custom siren path
        use_wandb: Whether to use wandb logging

    Returns:
        Path to best checkpoint
    """
    from basemodels.nfn import main as train_nfn_main

    # Extract INR config from kwargs
    inr_config = kwargs.get('inr_config', None)
    siren_path = kwargs.get('siren_path', None)

    extra_aug = kwargs.get('extra_aug', 0)

    # Use PathConfig for INR-config-aware paths
    path_config = PathConfig(base_path=base_path)

    # Determine siren path
    if siren_path is None:
        siren_path = path_config.get_siren_dir(dataset=dataset_name, inr_config=inr_config)

    # Determine save directory (INR-config-aware)
    save_dir = path_config.get_basemodel_dir(model="nfn", dataset=dataset_name, inr_config=inr_config)
    os.makedirs(save_dir, exist_ok=True)

    # Load config from basemodels/configs/nfn.yaml
    config_path = os.path.join(SRC_DIR, "basemodels", "configs", "nfn.yaml")
    cfg = load_config(config_path)

    # Override with INR-config-aware paths and dataset
    cfg.data_name = dataset_name
    cfg.data_root_dir = base_path
    cfg.siren_clf_dir = save_dir

    # Override dset paths
    if 'dset' not in cfg:
        cfg['dset'] = {}
    cfg['dset']['siren_path'] = siren_path

    # Override other kwargs if provided
    if 'batch_size' in kwargs:
        cfg.batch_size = kwargs['batch_size']
    if 'max_steps' in kwargs:
        cfg.max_steps = kwargs['max_steps']
    if 'lr' in kwargs:
        cfg.opt.lr = kwargs['lr']
    if 'seed' in kwargs:
        cfg.seed = kwargs['seed']
    if extra_aug > 0:
        cfg.extra_aug = extra_aug

            # cfg['inr_config'] = {
            #     'hidden_layers': kwargs["inr_hidden_layers"],
            #     'hidden_features': kwargs["inr_hidden_features"],
            #     'first_omega_0': kwargs["inr_first_omega_0"],
            #     'hidden_omega_0': kwargs["inr_hidden_omega_0"],
            # }

    cfg.hidden_features = inr_config.width
    cfg.hidden_layers = inr_config.depth
    cfg.first_omega_0 = inr_config.scale
    cfg.hidden_omega_0 = inr_config.scale

    # _load_victim()
    # Create wandb manager
    wandb_manager = WandbManager(enabled=kwargs.get('use_wandb', False))

    # Run training
    train_nfn_main(cfg, wandb_manager)

    return os.path.join(save_dir, "best.pt")


def train_nft(dataset_name: str, base_path: str,
              train_encoder: bool = True, train_classifier: bool = True, **kwargs) -> Dict[str, str]:
    """
    Train NFT (Neural Functional Transformer) - 2-stage pipeline.
    Stage 1: Train AutoEncoder (inr2array)
    Stage 2: Train TransformerClassifier

    Args:
        dataset_name: 'mnist', 'fashion', or 'cifar'
        base_path: Base path for data and checkpoints
        train_encoder: Whether to train encoder
        train_classifier: Whether to train classifier
        inr_config: Optional INRConfig for ablation studies
        siren_path: Optional custom siren path
        use_wandb: Whether to use wandb logging

    Returns:
        Dict with paths to best checkpoints
    """
    from basemodels.inr2array import train_and_eval as train_inr2array
    from basemodels.nft import main as train_nft_classifier

    # Extract INR config from kwargs
    inr_config = kwargs.get('inr_config', None)
    siren_path = kwargs.get('siren_path', None)

    latent_dim = kwargs.get('latent_dim', 256)
    extra_aug = kwargs.get('extra_aug', 0)

    # Use PathConfig for INR-config-aware paths
    path_config = PathConfig(base_path=base_path)

    
    # Determine siren path
    if siren_path is None:
        siren_path = path_config.get_siren_dir(dataset=dataset_name, inr_config=inr_config)

    # Determine save directories (INR-config-aware)
    base_model_dir = path_config.get_basemodel_dir(model="nft", dataset=dataset_name, inr_config=inr_config, latent_dim=latent_dim)
    inr2array_dir = os.path.join(base_model_dir, "inr2array")
    classifier_dir = os.path.join(base_model_dir, "classifier")
    os.makedirs(inr2array_dir, exist_ok=True)
    os.makedirs(classifier_dir, exist_ok=True)

    results = {}

    # Stage 1: Train AutoEncoder (inr2array)
    # Load dataset-specific config
    config_path = os.path.join(SRC_DIR, "basemodels", "configs", f"inr2array_{dataset_name}.yaml")
    cfg = load_config(config_path)

    # Override with INR-config-aware paths
    cfg.data_name = dataset_name
    cfg.data_root_dir = base_path
    cfg.inr2array_model_dir = inr2array_dir

    # Override dset paths
    if 'dset' not in cfg:
        cfg['dset'] = {}
    cfg['dset']['siren_path'] = siren_path
    cfg['dset']['data_path'] = os.path.join(base_path, 'raw')

    # Override other kwargs
    if 'batch_size' in kwargs:
        cfg.bs = kwargs['batch_size']
    if 'total_steps' in kwargs:
        cfg.total_steps = kwargs['total_steps']
    if 'lr' in kwargs:
        cfg.lr = kwargs['lr']
    if 'extra_aug' in kwargs: 
        cfg.extra_aug = extra_aug
    if 'latent_dim' in kwargs: 
        cfg['pool_cls']['latent_dim'] = kwargs['latent_dim']

    if train_encoder:
        # Create wandb manager
        wandb_manager = WandbManager(enabled=kwargs.get('use_wandb', False))

        # Run training
        train_inr2array(cfg, wandb_manager=wandb_manager)
        results["encoder"] = os.path.join(inr2array_dir, "best_nfnet.pt")

    # Stage 2: Train Classifier
    if train_classifier:
        # Create wandb manager
        wandb_manager = WandbManager(enabled=kwargs.get('use_wandb', False))

        # Load classifier config
        config_path = os.path.join(SRC_DIR, "basemodels", "configs", "nft.yaml")
        clf_cfg = load_config(config_path)
        clf_cfg['inr2array'] = cfg
        clf_cfg['latent_clf_dir'] = classifier_dir
        clf_cfg['inr2array_model_dir'] = inr2array_dir

        # Override with paths
        clf_cfg.data_name = dataset_name

        # Override other kwargs
        if 'n_epochs' in kwargs:
            clf_cfg.n_epochs = kwargs['n_epochs']
        if 'lr' in kwargs:
            clf_cfg.lr = kwargs['lr']

        # Run training
        train_nft_classifier(clf_cfg, wandb_manager=wandb_manager)
        results["classifier"] = os.path.join(classifier_dir, "best.pt")

    return results


def train_scalegmn(dataset_name: str, base_path: str, **kwargs) -> str:
    """
    Train ScaleGMN (Scale-Equivariant Graph MetaNetworks).

    Args:
        dataset_name: 'mnist', 'fashion', or 'cifar'
        base_path: Base path for data and checkpoints
        inr_config: Optional INRConfig for ablation studies
        siren_path: Optional custom siren path
        use_wandb: Whether to use wandb logging

    Returns:
        Path to best checkpoint
    """
    from basemodels.scalegmn import main as train_scalegmn_main
    from basemodels.utils.scalegmn.utils.helpers import update_common_args
    # Extract INR config from kwargs
    inr_config = kwargs.get('inr_config', None)
    siren_path = kwargs.get('siren_path', None)

    extra_aug = kwargs.get('extra_aug', 0)
    # Use PathConfig for INR-config-aware paths
    path_config = PathConfig(base_path=base_path)

    # Determine siren path
    if siren_path is None:
        siren_path = path_config.get_siren_dir(dataset=dataset_name, inr_config=inr_config)

    # Determine save directory (INR-config-aware)
    save_dir = path_config.get_basemodel_dir(model="scalegmn", dataset=dataset_name, inr_config=inr_config)
    os.makedirs(save_dir, exist_ok=True)

    # Load dataset-specific config from basemodels/configs/
    config_path = os.path.join(SRC_DIR, "basemodels", "configs", f"scalegmn_{dataset_name}.yaml")
    conf = load_config(config_path)

    # Override with INR-config-aware paths
    conf['save_dir'] = save_dir
    conf['data']['dataset_path'] = siren_path
    conf['data']['split_path'] = os.path.join(siren_path, 'splits.json')
    conf['data']['extra_aug'] = extra_aug

    # if 'x_adv_path' not in conf['data']:
    #     conf['data']['x_adv_path'] = None
    # if 'inr_adv_path' not in conf['data']:
    #     conf['data']['inr_adv_path'] = None

    # Update layer_layout if inr_config is provided
    if inr_config is not None:
        # layer_layout is [input_dim, hidden_widths..., output_dim]
        # For SIREN: [2, width, width, ..., 1] with depth hidden layers
        layer_layout = [2] + [inr_config.width] * (inr_config.depth + 1) + [1 if dataset_name != 'cifar' else 3]
        conf['data']['layer_layout'] = layer_layout

    # Override other kwargs
    # if 'batch_size' in kwargs:
    #     conf['batch_size'] = kwargs['batch_size']
    if 'num_epochs' in kwargs:
        conf['train_args']['num_epochs'] = kwargs['num_epochs']
    # if 'lr' in kwargs:
    #     conf['optimization']['optimizer_args']['lr'] = kwargs['lr']

    # Set wandb
    conf['wandb'] = kwargs.get('use_wandb', False)
    conf = update_common_args(conf)

    # Create wandb manager
    wandb_manager = WandbManager(enabled=kwargs.get('use_wandb', False))

    # Run training
    train_scalegmn_main(conf, wandb_manager)

    return os.path.join(save_dir, "best.pt")


def train_mwt(dataset_name: str, base_path: str,
              epochs: int = 10, batch_size: int = 16, **kwargs) -> str:
    """
    Train MWT (Meta Weight Transformer).

    Args:
        dataset_name: 'mnist', 'fashion', or 'cifar10'
        base_path: Base path for data and checkpoints
        epochs: Number of training epochs
        batch_size: Batch size
        inr_config: INRConfig object for custom INR architecture
        use_wandb: Whether to use wandb logging

    Returns:
        Path to best checkpoint
    """
    from basemodels.mwt import main as train_mwt_main

    # Extract INR config for architecture params
    inr_config = kwargs.get('inr_config', None)

    # Use PathConfig for INR-config-aware checkpoint path
    path_config = PathConfig(base_path=base_path)

    # MWT uses dataset names: 'mnist', 'fashionmnist', 'cifar10'
    mwt_dataset_map = {
        "mnist": "mnist",
        "fashion": "fashionmnist",
        "cifar": "cifar10",
    }
    mwt_dataset = mwt_dataset_map.get(dataset_name, dataset_name)

    # Generate run name
    if inr_config is not None:
        inr_suffix = f"_d{inr_config.depth}_w{inr_config.width}_s{inr_config.scale}"
    else:
        inr_suffix = ""
    run_name = f"mwt_{mwt_dataset}{inr_suffix}_{time.strftime('%m%d_%H%M%S')}"

    # Get INR-config-aware save directory
    save_dir = path_config.get_basemodel_dir(model="mwt", dataset=dataset_name, inr_config=inr_config)
    os.makedirs(save_dir, exist_ok=True)

    # Load config from basemodels/configs/mwt.yaml
    config_path = os.path.join(SRC_DIR, "basemodels", "configs", "mwt.yaml")
    conf = load_config(config_path)

    # Override with provided parameters
    conf['name'] = run_name
    conf['dataset'] = mwt_dataset
    conf['data_name'] = dataset_name
    conf['epochs'] = epochs
    conf['batch_size'] = batch_size
    conf['save_dir'] = save_dir
    conf['base_path'] = base_path

    # Override INR architecture if inr_config is provided
    # if inr_config is not None:
    #     conf['siren_depth'] = inr_config.depth + 1  # MWT siren_depth includes output layer
    #     conf['dim'] = inr_config.width
    #     conf['omega'] = float(inr_config.scale)

    if 'siren_dim' not in conf:
        conf['siren_dim'] = [conf['dim']] * conf['siren_depth']

    # Override other kwargs
    recognized_args = {
        "lr_siren_rgb", "lr_classifier", "lr_sgd_lrs", "weight_decay",
        "inner_steps", "inner_steps_test", "modulation_scale", "cls_loss_weight",
        "shared_lr", "classifier_depth", "mlp_mult", "subsample_points",
        "augmentations", "stages", "auto_cast", "device"
    }
    for key, value in kwargs.items():
        if key in recognized_args:
            conf[key] = value

    # Set wandb
    conf['wandb'] = kwargs.get('use_wandb', False)

    # Create wandb manager
    wandb_manager = WandbManager(enabled=kwargs.get('use_wandb', False))

    # Run training
    train_mwt_main(conf, wandb_manager)

    return os.path.join(save_dir, "best.pt")


def _ensure_dws_splits_json(siren_path: str, dataset_name: str, extra_augs: int = 0):
    """
    Ensure splits.json exists for DWS training. Generate if not present.

    Args:
        siren_path: Path to SIREN weights directory
        dataset_name: 'mnist', 'fashion', or 'cifar'
    """
    import json
    import re

    if extra_augs > 0:
        splits_file = os.path.join(siren_path, f"splits_extra_aug_{extra_augs}.json")
    else:
        splits_file = os.path.join(siren_path, "splits.json")

    if os.path.exists(splits_file):
        return  # Already exists

    print(f"Generating splits.json for {siren_path}...")

    # Find all SIREN weight files
    prefix = "randinit_smaller"
    idx_pattern = r"net(\d+)\.pth"
    label_pattern = r"_(\d)s"
    idx_to_path, idx_to_label = {}, {}

    for label_dir in glob.glob(os.path.join(siren_path, f"{prefix}_[0-9]s")):
        for pth_file in glob.glob(os.path.join(label_dir, "*.pth")):
            match = re.search(idx_pattern, pth_file)
            if match:
                idx = int(match.group(1))
                idx_to_path[idx] = pth_file
                label_match = re.search(label_pattern, pth_file)
                if label_match:
                    idx_to_label[idx] = int(label_match.group(1))

    if not idx_to_path:
        raise FileNotFoundError(f"No SIREN weight files found in {siren_path}")

    # Define split points based on dataset
    total_samples = len(idx_to_path)
    if dataset_name == "cifar":
        val_point = min(45000, int(total_samples * 0.9))
        test_point = min(50000, int(total_samples * 0.95))
    else:  # mnist, fashion
        val_point = min(55000, int(total_samples * 0.9))
        test_point = min(60000, int(total_samples * 0.95))

    # Build splits
    sorted_indices = sorted(idx_to_path.keys())
    data_split = {
        "train": {"path": [], "label": []},
        "val": {"path": [], "label": []},
        "test": {"path": [], "label": []}
    }

    for i, idx in enumerate(sorted_indices):
        if i < val_point:
            split = "train"
        elif i < test_point:
            split = "val"
        else:
            split = "test"
        data_split[split]["path"].append(idx_to_path[idx])
        data_split[split]["label"].append(idx_to_label.get(idx, 0))

    # Save splits.json
    with open(splits_file, "w") as f:
        json.dump(data_split, f, indent=2)

    print(f"Generated splits.json with {len(data_split['train']['path'])} train, "
          f"{len(data_split['val']['path'])} val, {len(data_split['test']['path'])} test samples")


def _ensure_dws_statistics(siren_path: str, dataset_name: str, max_samples: int = 10000, extra_augs: int = 0):
    """
    Ensure statistics.pth exists for DWS training. Generate if not present.

    Args:
        siren_path: Path to SIREN weights directory (must have splits.json)
        dataset_name: 'mnist', 'fashion', or 'cifar'
        max_samples: Maximum number of samples to use for computing statistics
    """
    import json

    if extra_augs > 0:
        statistics_file = os.path.join(siren_path, f"statistics_extra_aug_{extra_augs}.pth")
    else:
        statistics_file = os.path.join(siren_path, "statistics.pth")

    if os.path.exists(statistics_file):
        return  # Already exists

    splits_file = os.path.join(siren_path, "splits.json")
    if not os.path.exists(splits_file):
        raise FileNotFoundError(f"splits.json not found at {siren_path}. Run _ensure_dws_splits_json first.")

    print(f"Generating statistics.pth for {siren_path}...")

    # Load splits.json
    with open(splits_file, "r") as f:
        data_split = json.load(f)

    # Get train paths
    train_paths = data_split.get("train", {}).get("path", [])
    if not train_paths:
        raise ValueError(f"No training samples found in {splits_file}")

    # Limit number of samples for efficiency
    sample_paths = train_paths[:max_samples]

    # Collect weights and biases from all samples
    all_weights = None  # Will be list of lists: all_weights[layer_idx] = [samples...]
    all_biases = None

    for i, path in enumerate(sample_paths):
        if i % 1000 == 0:
            print(f"  Processing sample {i}/{len(sample_paths)}...")
        try:
            state_dict = torch.load(path, map_location="cpu")
            # Extract weights and biases (permute weights as DWS expects)
            weights = [v.permute(1, 0).unsqueeze(-1) for k, v in state_dict.items() if "weight" in k]
            biases = [v.unsqueeze(-1) for k, v in state_dict.items() if "bias" in k]

            if all_weights is None:
                # Initialize lists for each layer
                all_weights = [[] for _ in range(len(weights))]
                all_biases = [[] for _ in range(len(biases))]

            for layer_idx, w in enumerate(weights):
                all_weights[layer_idx].append(w)
            for layer_idx, b in enumerate(biases):
                all_biases[layer_idx].append(b)
        except Exception as e:
            print(f"  Warning: Failed to load {path}: {e}")
            continue

    if all_weights is None:
        raise ValueError(f"No valid samples found in {splits_file}")

    # Stack and compute statistics for each layer
    weights_mean = []
    weights_std = []
    biases_mean = []
    biases_std = []

    for layer_idx in range(len(all_weights)):
        # Stack all samples for this layer: [batch, ...]
        stacked_w = torch.stack(all_weights[layer_idx], dim=0)
        stacked_b = torch.stack(all_biases[layer_idx], dim=0)

        # Compute mean and std across batch dimension (dim=0)
        weights_mean.append(stacked_w.mean(0))
        weights_std.append(stacked_w.std(0))
        biases_mean.append(stacked_b.mean(0))
        biases_std.append(stacked_b.std(0))

    # Create statistics dict
    statistics = {
        "weights": {"mean": weights_mean, "std": weights_std},
        "biases": {"mean": biases_mean, "std": biases_std},
    }

    # Save statistics.pth
    torch.save(statistics, statistics_file)
    print(f"Generated statistics.pth with {len(sample_paths)} samples, {len(weights_mean)} layers")


def train_dws(dataset_name: str, base_path: str,
              epochs: int = 100, batch_size: int = 512, **kwargs) -> str:
    """
    Train DWS (Deep Weight Space) classifier.

    Args:
        dataset_name: 'mnist', 'fashion', or 'cifar'
        base_path: Base path for data and checkpoints
        epochs: Number of training epochs
        batch_size: Batch size
        inr_config: INRConfig object for custom INR architecture
        siren_path: Path to SIREN weights directory (overrides inr_config path)
        use_wandb: Whether to use wandb logging

    Returns:
        Path to best checkpoint
    """
    from basemodels.dws import main as train_dws_main

    # Extract INR config for INR-config-aware paths
    inr_config = kwargs.get('inr_config', None)
    siren_path = kwargs.get('siren_path', None)

    # Use PathConfig for INR-config-aware paths
    path_config = PathConfig(base_path=base_path)

    # Get siren_path from INR config if not explicitly provided
    if siren_path is None:
        siren_path = path_config.get_siren_dir(dataset=dataset_name, inr_config=inr_config)

    # if kwargs.get('extra_aug', 0) > 0:
    #     siren_path = os.path.join(siren_path,)
    # Ensure splits.json and statistics.pth exist for DWS (generate if missing)
    if siren_path is not None:
        _ensure_dws_splits_json(siren_path, dataset_name, extra_augs=kwargs.get('extra_aug', 0))
        _ensure_dws_statistics(siren_path, dataset_name, extra_augs=kwargs.get('extra_aug', 0))

    # Get INR-config-aware save directory
    save_dir = path_config.get_basemodel_dir(model="dws", dataset=dataset_name, inr_config=inr_config, extra_aug=kwargs.get('extra_aug', 0))
    os.makedirs(save_dir, exist_ok=True)

    # Load config from basemodels/configs/dws.yaml
    config_path = os.path.join(SRC_DIR, "basemodels", "configs", "dws.yaml")
    conf = load_config(config_path)

    # Override with provided parameters
    conf['dataset_name'] = dataset_name
    conf['base_path'] = base_path
    conf['n_epochs'] = epochs
    conf['batch_size'] = batch_size
    conf['save_path'] = save_dir
    conf['siren_path'] = siren_path
    conf['extra_aug'] = kwargs.get('extra_aug', 0)

    # Override with kwargs (convert key formats)
    kwarg_mapping = {
        'lr': 'lr',
        'eval_every': 'eval_every',
        'normalize': 'normalize',
        'augmentation': 'augmentation',
        'permutation': 'permutation',
        'n_samples': 'n_samples',
        'num_workers': 'num_workers',
        'model_type': 'model_type',
        'dim_hidden': 'dim_hidden',
        'n_hidden': 'n_hidden',
        'reduction': 'reduction',
        'n_fc_layers': 'n_fc_layers',
        'set_layer': 'set_layer',
        'n_out_fc': 'n_out_fc',
        'do_rate': 'do_rate',
        'add_bn': 'add_bn',
        'diagonal': 'diagonal',
        'optim': 'optim',
        'seed': 'seed',
        'gpu': 'gpu',
    }
    for kwarg_key, conf_key in kwarg_mapping.items():
        if kwarg_key in kwargs:
            conf[conf_key] = kwargs[kwarg_key]

    # Set sensible defaults if not in kwargs (important for DWS)
    if 'num_workers' not in kwargs:
        conf['num_workers'] = 0  # Must be 0 to avoid pickling issues with module imports

    # Set wandb
    conf['wandb'] = kwargs.get('use_wandb', False)

    # Create wandb manager
    wandb_manager = WandbManager(enabled=kwargs.get('use_wandb', False))

    # Run training
    train_dws_main(conf, wandb_manager)

    return os.path.join(save_dir, "best.pt")


class VictimWrapper(nn.Module):
    """
    Unified wrapper for victim models that takes INR weights and returns logits.

    This wrapper provides a consistent interface for different victim models:
    - NFT: INR -> nfnet.encode() -> embedding -> clf -> logits
    - NFN: INR -> nfnet -> logits
    - DWS: INR (converted) -> dws -> logits
    - ScaleGMN: INR (converted to PyG) -> scalegmn -> logits
    """

    def __init__(self, model_type: str, model_dict: Dict[str, Any], device: str = "cuda"):
        """
        Initialize the victim wrapper.

        Args:
            model_type: One of 'nft', 'nfn', 'dws', 'scalegmn'
            model_dict: Dictionary containing loaded model(s) and config
            device: Device to use
        """
        super().__init__()
        self.model_type = model_type
        self.device = device

        if model_type == "nft":
            self.nfnet = model_dict["nfnet"]  # AutoEncoder for INR -> embedding
            self.clf = model_dict["clf"]  # TransformerClassifier for embedding -> logits
        elif model_type == "nfn":
            self.nfnet = model_dict["nfnet"]  # InvariantNFN for INR -> logits
        elif model_type == "dws":
            self.dws = model_dict["dws"]  # DWSModelForClassification
            self.weight_shapes = model_dict.get("weight_shapes")
            self.bias_shapes = model_dict.get("bias_shapes")
        elif model_type == "scalegmn":
            self.scalegmn = model_dict["scalegmn"]
            self.config = model_dict.get("config", {})
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

    def forward(self, wsfeat: "WeightSpaceFeatures") -> torch.Tensor:
        """
        Forward pass: INR weights -> logits.

        Args:
            wsfeat: WeightSpaceFeatures containing INR weights and biases

        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        if self.model_type == "nft":
            # NFT: INR -> embedding -> logits
            embedding = self.nfnet.encode(wsfeat)
            batch_size = embedding.shape[0]
            logits = self.clf(embedding.view(batch_size, 16, 256))
            return logits

        elif self.model_type == "nfn":
            # NFN: INR -> logits directly
            logits = self.nfnet(wsfeat)
            return logits

        elif self.model_type == "dws":
            # DWS: Convert WeightSpaceFeatures to DWS format, then classify
            weights_dws, biases_dws = wsfeat_to_dws(wsfeat)
            logits = self.dws((weights_dws, biases_dws))
            return logits

        elif self.model_type == "scalegmn":
            # ScaleGMN: Convert to PyG batch format, then classify
            # batch_params = get_scalegmn_batch_params(wsfeat, self.config)
            batch_params = get_scalegmn_batch_params(self.config)
            pyg_batch = wsfeat_to_pyg_batch(wsfeat=wsfeat, **batch_params)
            logits = self.scalegmn(pyg_batch)
            return logits

        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

    def eval(self):
        """Set all submodels to eval mode."""
        super().eval()
        if self.model_type == "nft":
            self.nfnet.eval()
            self.clf.eval()
        elif self.model_type == "nfn":
            self.nfnet.eval()
        elif self.model_type == "dws":
            self.dws.eval()
        elif self.model_type == "scalegmn":
            self.scalegmn.eval()
        return self

    def train(self, mode: bool = True):
        """Set all submodels to train mode."""
        super().train(mode)
        if self.model_type == "nft":
            self.nfnet.train(mode)
            self.clf.train(mode)
        elif self.model_type == "nfn":
            self.nfnet.train(mode)
        elif self.model_type == "dws":
            self.dws.train(mode)
        elif self.model_type == "scalegmn":
            self.scalegmn.train(mode)
        return self


class Attacks:
    """
    Unified attack orchestrator for INR-based classifiers.

    Supports:
        - Training: NFN, NFT (2-stage), ScaleGMN, MWT, DWS
        - Attack types: gaussian, transfer, e2e, i2i (hypernet), i2e-fd, i2e-naive
        - Attack spaces: image, inr (weight-space), embedding
        - Victim models: nft, nfn, scalegmn, mwt, dws

    Example usage:
        # Training a model
        mgr = Attacks(attack_space="image", attack_type="gaussian",
                      dataset_name="mnist", victim_model="nft")
        mgr.train_basemodel(model_type="nft", gpu_ids=[4, 5, 6, 7])

        # Running an attack
        result = mgr.run(eps=0.3, steps=20)
    """

    # Supported configurations
    SUPPORTED_MODELS = ["nft", "nfn", "scalegmn", "mwt", "dws"]
    SUPPORTED_ATTACK_TYPES = ["gaussian", "transfer", "e2e", "i2i", "i2i-hypernet", "i2e-fd", "i2e-naive", "i2i-fd", "i2i-naive"]
    SUPPORTED_ATTACK_SPACES = ["image", "inr", "embedding"]
    SUPPORTED_DATASETS = ["mnist", "fashion", "cifar"]
    SUPPORTED_DEFENSES = ["gaussian_noise", "diffusion", "embedding_at", "full_pipeline_at", None]

    def __init__(self,
                 attack_space: str,
                 attack_type: str,
                 dataset_name: str,
                 victim_model: str,
                 base_path: str,
                 wandb_manager: Optional[WandbManager] = None,
                 defense_config: Optional[Dict[str, Any]] = None,
                #  gpu_ids: List[int] = None,
        ):

        # self.data_loader_map = {
        #     "image": self._build_original_loader,
        #     "inr": self._build_original_and_inr_loader,
        #     "embedding": self._build_original_and_inr_and_embedding_loader,
        # }

        self.attack_space = attack_space
        self.attack_type = attack_type
        self.dataset_name = dataset_name
        self.victim_model = victim_model
        self.base_path = base_path
        # self.gpu_ids = gpu_ids if gpu_ids else [0]

        # Initialize centralized path configuration
        self.path_config = PathConfig(base_path=base_path)

        # WandB manager for experiment tracking
        self._wandb_manager = wandb_manager

        # Defense configuration
        self.defense_config = defense_config
        self.defense_enabled = defense_config is not None and defense_config.get("enabled", False)
        self.defense_type = defense_config.get("type") if defense_config else None
        self.defense_params = defense_config.get("params", {}) if defense_config else {}

        # # Set GPU visibility
        # if gpu_ids:
        #     set_visible_gpus(gpu_ids)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Generate attack name for logging
        self.attack_name = f"{self.attack_space}_{self.attack_type}_{self.dataset_name}_{self.victim_model}_{time.strftime('%m%d_%H%M%S')}"

        # Setup experiment paths using PathConfig
        # self.exp_base_path = os.path.join(
        #     self.base_path, "experiments", f"{self.attack_space}-space-attacks",
        #     self.attack_type, self.dataset_name
        # )
        # self.exp_log_path = os.path.join(self.exp_base_path, "logs")
        self.exp_plot_path = self.path_config.ensure_attack_plot_dir(
            attack_type=self.attack_type,
            dataset=self.dataset_name,
            victim_model=self.victim_model,
        )
        # os.makedirs(self.exp_base_path, exist_ok=True)
        # os.makedirs(self.exp_log_path, exist_ok=True)

        # INR configuration (for experiment suites)
        self.inr_config = None
        self.custom_siren_path = None

    @property
    def wandb(self) -> WandbManager:
        """Get wandb manager, creating default disabled one if not provided."""
        if self._wandb_manager is None:
            self._wandb_manager = WandbManager(enabled=False)
        return self._wandb_manager

    def set_wandb_manager(self, manager: WandbManager):
        """Set wandb manager (for suite integration)."""
        self._wandb_manager = manager

    # ------------------------------
    # Experiment Suite Integration
    # ------------------------------
    def set_inr_config(self, inr_config):
        """Set custom INR configuration for experiment suites.

        This method allows experiment orchestration frameworks to override
        the default INR paths to support ablation studies with different
        SIREN configurations (width, depth, frequency scaling).

        Args:
            inr_config: INRConfig object or dict with keys:
                - depth: int (0, 1, 3)
                - width: int (16, 32, 64)
                - scale: int (10, 30, 60)
                - augment_count: int (1, 5, 10, 20)

        Example:
            from experiments.inr_config_manager import INRConfig

            mgr = Attacks(...)
            mgr.set_inr_config(INRConfig(depth=3, width=64, scale=30))
            result = mgr.run()
        """
        # Handle both INRConfig objects and dicts
        if hasattr(inr_config, 'get_inr_path'):
            self.inr_config = inr_config
            self.custom_siren_path = inr_config.get_inr_path(
                self.base_path,
                self.dataset_name
            )
        elif isinstance(inr_config, dict):
            # Import here to avoid circular dependency
            from experiments.inr_config_manager import INRConfig
            self.inr_config = INRConfig(**inr_config)
            self.custom_siren_path = self.inr_config.get_inr_path(
                self.base_path,
                self.dataset_name
            )
        else:
            raise ValueError(f"inr_config must be INRConfig object or dict, got {type(inr_config)}")

    def get_siren_path(self):
        """Get SIREN path (custom or default).

        Returns:
            Path to SIREN weights directory
        """
        if self.custom_siren_path:
            return self.custom_siren_path
        else:
            return os.path.join(self.base_path, "sirens", f"siren_{self.dataset_name}_wts")

    def _get_basemodel_checkpoint_path(self, **kwargs) -> str:
        """Get the expected base model checkpoint path based on victim model and INR config.

        Returns:
            Path to the base model checkpoint file
        """
        if self.victim_model in ("nft",):
            # NFT uses inr2array checkpoint
            return self.path_config.get_inr2array_checkpoint(
                model=self.victim_model,
                dataset=self.dataset_name,
                inr_config=self.inr_config,
                latent_dim=kwargs.get('latent_dim', 256),
                extra_aug=kwargs.get('extra_aug', 0),
            )
        elif self.victim_model in ("nfn", "scalegmn", "dws", "mwt"):
            return self.path_config.get_basemodel_checkpoint(
                model=self.victim_model,
                dataset=self.dataset_name,
                inr_config=self.inr_config,
                extra_aug=kwargs.get('extra_aug', 0),
            )
        else:
            return self.path_config.get_basemodel_checkpoint(
                model=self.victim_model,
                dataset=self.dataset_name,
                inr_config=self.inr_config,
                extra_aug=kwargs.get('extra_aug', 0),
            )

    def ensure_basemodel_trained(self, **kwargs) -> bool:
        """Check if base model checkpoint exists, and train if not.

        This ensures that for INR ablation experiments, the base model is trained
        on the specific INR configuration before running attacks.

        Args:
            **kwargs: Additional arguments passed to train_basemodel()

        Returns:
            True if model was already trained or training succeeded, False otherwise
        """
        ckpt_path = self._get_basemodel_checkpoint_path(**kwargs)

        # For NFT, also check if .hydra/config.yaml exists (needed for model loading)
        config_path = None
        classifier_ckpt_path = None
        if self.victim_model == "nft":
            config_path = os.path.join(SRC_DIR, "basemodels", "configs", "nft.yaml")
            # config_path = self.path_config.get_hydra_config(
            #     model="nft", dataset=self.dataset_name, subdir="inr2array", inr_config=self.inr_config
            # )
            cfg = load_config(config_path)  # Verify config can be loaded
            kwargs['config'] = cfg  # Pass config to training function

            # NFT also requires classifier checkpoint
            if "latent_dim" in kwargs:
                latent_dim = kwargs['latent_dim']
            else:
                latent_dim = None
            classifier_ckpt_path = self.path_config.get_classifier_checkpoint(
                model="nft", dataset=self.dataset_name, inr_config=self.inr_config, latent_dim=latent_dim
            )

        if os.path.exists(ckpt_path):
            # For NFT, also verify config exists and classifier checkpoint exists
            if config_path and not os.path.exists(config_path):
                print(f"Base model checkpoint found but config missing: {config_path}")
                print(f"Retraining to generate complete checkpoint...")
            elif classifier_ckpt_path and not os.path.exists(classifier_ckpt_path):
                print(f"NFT encoder checkpoint found: {ckpt_path}")
                print(f"But classifier checkpoint missing: {classifier_ckpt_path}")
                print(f"Training classifier only...")
                # Train only the classifier, not the encoder
                kwargs['train_encoder'] = False
                kwargs['train_classifier'] = True
            else:
                print(f"Base model checkpoint found: {ckpt_path}")
                return True

        if not os.path.exists(ckpt_path):
            print(f"Base model checkpoint NOT found: {ckpt_path}")
        print(f"Training {self.victim_model.upper()} for {self.dataset_name}...")

        if self.inr_config is not None:
            print(f"INR config: depth={self.inr_config.depth if hasattr(self.inr_config, 'depth') else self.inr_config.get('depth', 1)}, "
                  f"width={self.inr_config.width if hasattr(self.inr_config, 'width') else self.inr_config.get('width', 32)}, "
                  f"scale={self.inr_config.scale if hasattr(self.inr_config, 'scale') else self.inr_config.get('scale', 30)}")

        try:
            result = self.train_basemodel(**kwargs)
            # Check if training succeeded by checking result status and checkpoint existence
            if result.get("status") == "failed":
                print(f"Base model training failed: {result.get('error', 'Unknown error')}")
                return False
            # Double-check checkpoint actually exists after training
            if not os.path.exists(ckpt_path):
                print(f"Training completed but checkpoint not found at: {ckpt_path}")
                return False
            print(f"Base model training completed. Checkpoint saved to: {ckpt_path}")
            return True
        except Exception as e:
            print(f"Failed to train base model: {e}")
            return False

    # ------------------------------
    # Defense Integration
    # ------------------------------
    def set_defense_config(self, defense_config: Dict[str, Any]):
        """Set defense configuration.

        Args:
            defense_config: Dictionary with keys:
                - enabled: bool
                - type: str ('gaussian_noise', 'diffusion', 'embedding_at', 'full_pipeline_at')
                - params: dict (defense-specific parameters)

        Example:
            mgr.set_defense_config({
                'enabled': True,
                'type': 'gaussian_noise',
                'params': {'sigma': 0.1, 'space': 'weight', 'num_samples': 1}
            })
        """
        self.defense_config = defense_config
        self.defense_enabled = defense_config.get("enabled", False)
        self.defense_type = defense_config.get("type")
        self.defense_params = defense_config.get("params", {})

        if self.defense_type and self.defense_type not in self.SUPPORTED_DEFENSES:
            raise ValueError(f"Unsupported defense type: {self.defense_type}. "
                           f"Choose from {self.SUPPORTED_DEFENSES}")

    def apply_defense(self, model: nn.Module, model_type: str = None) -> nn.Module:
        """Apply defense wrapper to a model.

        Args:
            model: Base classifier model
            model_type: Type of model ('nft', 'nfn', etc.)

        Returns:
            Defended model (or original if defense not enabled)
        """
        if not self.defense_enabled or self.defense_type is None:
            return model

        model_type = model_type or self.victim_model

        print(f"Applying {self.defense_type} defense with params: {self.defense_params}")

        if self.defense_type == "gaussian_noise":
            num_classes = 10  # Default for MNIST/Fashion/CIFAR
            return create_defended_model(
                model=model,
                model_type=model_type,
                sigma=self.defense_params.get("sigma", 0.1),
                space=self.defense_params.get("space", "weight"),
                num_samples=self.defense_params.get("num_samples", 1),
                num_classes=num_classes,
            )

        elif self.defense_type == "diffusion":
            # Diffusion defense requires image preprocessing
            # This is handled differently - return model as-is and use denoiser separately
            print("Note: Diffusion defense is applied at image level, not as model wrapper")
            return model

        elif self.defense_type in ("embedding_at", "full_pipeline_at"):
            # AT defenses require training - return model as-is during evaluation
            # The defense effect comes from the trained model weights
            print(f"Note: {self.defense_type} defense is applied during training")
            return model

        else:
            print(f"Warning: Unknown defense type {self.defense_type}, returning original model")
            return model

    def get_diffusion_denoiser(self) -> Optional[DiffusionDenoiser]:
        """Get diffusion denoiser if defense is configured.

        Returns:
            DiffusionDenoiser instance or None
        """
        if not self.defense_enabled or self.defense_type != "diffusion":
            return None

        config = DiffusionConfig(
            timestep=self.defense_params.get("timestep", 100),
            multistep=self.defense_params.get("multistep", False),
            mode=self.defense_params.get("mode", "denoise_only"),
            model_path=self.defense_params.get("model_path"),
        )

        return DiffusionDenoiser(
            dataset=self.dataset_name,
            config=config,
            device=str(self.device),
        )

    def get_result_dict(self, result: Any = None) -> Dict[str, Any]:
        """Standardize result format across all attack types.

        Converts various attack result formats into a unified dictionary
        schema for centralized results tracking.

        Args:
            result: Raw result from run() method (dict or None)

        Returns:
            Standardized result dictionary with keys:
                - clean_acc: float
                - adv_acc: float
                - total: int (total samples)
                - eps: float (optional)
                - steps: int (optional)
                - gamma: float (optional)
                - status: str ('success' or 'failed')
        """
        if result is None:
            result = {}

        # Ensure result is a dict
        if not isinstance(result, dict):
            result = {"raw_result": result}

        # Standardize keys
        standardized = {
            "clean_acc": result.get("clean_acc", 0.0),
            "adv_acc": result.get("adv_acc", 0.0),
            "total": result.get("total", result.get("total_samples", 0)),
            "eps": result.get("eps", None),
            "steps": result.get("steps", None),
            "gamma": result.get("gamma", None),
            "status": result.get("status", "success"),
            # Defense information
            "defense_enabled": self.defense_enabled,
            "defense_type": self.defense_type,
            "defense_params": self.defense_params if self.defense_enabled else None,
        }

        # Add any additional fields from result
        for key in ["error_msg", "checkpoint_path", "training_time_sec", "attack_time_sec"]:
            if key in result:
                standardized[key] = result[key]

        return standardized

    # ------------------------------
    # Training API
    # ------------------------------
    def train_basemodel(
        self,
        model_type: str = None,
        # gpu_ids: List[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Train a baseline model.

        Args:
            model_type: 'nfn', 'nft', 'scalegmn', or 'mwt'. Defaults to self.victim_model.
            gpu_ids: List of GPU IDs to use. Defaults to self.gpu_ids.
            **kwargs: Additional training arguments passed to the model trainer.

        Returns:
            Dict containing checkpoint paths and training info.

        Example:
            mgr = Attacks(attack_space="image", attack_type="gaussian",
                          dataset_name="mnist", victim_model="nft", gpu_ids=[4, 5, 6, 7])
            result = mgr.train_basemodel()  # Trains NFT
            result = mgr.train_basemodel(model_type="scalegmn")  # Trains ScaleGMN
        """
        model_type = model_type or self.victim_model
        # gpu_ids = gpu_ids or self.gpu_ids

        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model_type: {model_type}. Choose from {self.SUPPORTED_MODELS}")

        print(f"\n{'='*60}")
        print(f"Training {model_type.upper()} on {self.dataset_name.upper()}")
        # print(f"Using GPUs: {gpu_ids}")
        print(f"{'='*60}\n")

        training_func_map = {
            "nfn": train_nfn,
            "nft": train_nft,
            "scalegmn": train_scalegmn,
            "mwt": train_mwt,
            "dws": train_dws,
        }

        train_func = training_func_map[model_type]

        # Pass INR config if available (for ablation studies)
        if self.inr_config is not None:
            kwargs['inr_config'] = self.inr_config
            kwargs['siren_path'] = self.get_siren_path()

        try:
            result = train_func(
                dataset_name=self.dataset_name,
                base_path=self.base_path,
                # gpu_ids=gpu_ids,
                **kwargs
            )

            print(f"\n{'='*60}")
            print(f"Training completed for {model_type.upper()}")
            if isinstance(result, dict):
                for key, path in result.items():
                    print(f"  {key}: {path}")
            else:
                print(f"  Checkpoint: {result}")
            print(f"{'='*60}\n")

            return {"model_type": model_type, "checkpoint": result, "status": "success"}

        except Exception as e:
            print(f"Training failed for {model_type}: {e}")
            import traceback
            traceback.print_exc()
            return {"model_type": model_type, "error": str(e), "status": "failed"}

    def train_all_models(self, **kwargs: Any) -> Dict[str, Any]:
        """
        Train all supported baseline models.

        Args:
            gpu_ids: List of GPU IDs to use.
            **kwargs: Additional training arguments.

        Returns:
            Dict mapping model names to their training results.
        """
        results = {}
        for model_type in self.SUPPORTED_MODELS:
            print(f"\n>>> Training {model_type}...")
            results[model_type] = self.train_basemodel(model_type=model_type, **kwargs)
        return results

    # ------------------------------
    # Public API
    # ------------------------------
    def run(
        self,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        """
        Entry point for running attacks.
        Currently we support full pipelines for image-space attacks:
          - gaussian
          - transfer
          - end-to-end / e2e
          - image to inr surrogate (i2i) aka hypernet
          - image to embedding surrogate (i2e) aka surrogate
            - i2e-fd: finite difference
            - i2e-naive: naive
        """
        # kwargs["exp_base_path"] = self.exp_base_path
        # kwargs["exp_log_path"] = self.exp_log_path
        kwargs["exp_plot_path"] = self.exp_plot_path

        # Pass INR config to attack functions for ablation study support
        if self.inr_config is not None:
            kwargs["inr_config"] = self.inr_config
            kwargs["siren_path"] = self.get_siren_path()
            # Also pass architecture params for INR model building
            inr_params = self.path_config.get_inr_architecture_params(self.inr_config)
            kwargs["inr_hidden_layers"] = inr_params["hidden_layers"]
            kwargs["inr_hidden_features"] = inr_params["hidden_features"]
            kwargs["inr_first_omega_0"] = inr_params["first_omega_0"]
            kwargs["inr_hidden_omega_0"] = inr_params["first_omega_0"]

        # Ensure base model is trained before running attacks
        # Skip for e2e attacks (MWT has its own training pipeline)
        skip_basemodel_check = kwargs.get("skip_basemodel_check", False)
        if not skip_basemodel_check and self.attack_type != "e2e":
            if not self.ensure_basemodel_trained(**kwargs):
                raise RuntimeError(
                    f"Base model training failed for {self.victim_model} on {self.dataset_name}. "
                    f"Cannot proceed with attack."
                )

        # Image-space attacks (default / main use case)
        if self.attack_space == "image":
            assert self.attack_type in ("gaussian", "transfer", "e2e", "i2i-hypernet", "i2i-fd", "i2i-naive", "i2e-fd", "i2e-naive")
            # Gaussian / transfer – use pre-generated or on-the-fly generated x_adv / inr_adv
            if self.attack_type in ("gaussian", "transfer"):
                return self._run_image_perturbation_attack(**kwargs)

            # End-to-end MWT pipeline
            if self.attack_type == "e2e":
                assert self.victim_model == "mwt", "e2e attack only supports MWT victim model"
                return run_end_to_end_attack(base_path=self.base_path, **kwargs)

            # Hypernet: train or attack (i2i or i2i-hypernet are the same)
            if self.attack_type == "i2i-hypernet":  # image to inr via hypernet
                assert self.victim_model in ("nfn", "nft", "scalegmn", "dws", "inr2vec"), "i2i attack only supports NFN, NFT, DWS, or ScaleGMN victim models"
                # Optional hyperparameter search mode
                if kwargs.get("i2i_search", False):
                    return self.run_i2i_hparam_search(**kwargs)

                # Ensure exp_ckpt_path is set using PathConfig
                if "exp_ckpt_path" not in kwargs or kwargs["exp_ckpt_path"] is None:
                    kwargs["exp_ckpt_path"] = self.path_config.ensure_attack_checkpoint_dir(
                        attack_type=self.attack_type,
                        dataset=self.dataset_name,
                        victim_model=self.victim_model,
                        inr_params=inr_params
                    )

                print(f"Training i2i surrogate for {self.attack_type} attack...")
                # Load victim model and wrap it for i2i attack
                inr_loader = self._build_original_and_inr_loader()
                victim_dict = self._load_victim_model(self.victim_model, self.dataset_name, inr_loader, **kwargs)
                victim_wrapped = VictimWrapper(self.victim_model, victim_dict, device=self.device)
                victim_wrapped.eval()


                print(f"Training hypernet for {self.attack_type} attack...")
                surrogate = run_train_hypernet(
                    dataset_name=self.dataset_name,
                    wandb_manager=self.wandb, 
                    victim=victim_wrapped,
                    base_path=self.base_path,
                    **kwargs)
                
                print(f"Running hypernet attack for {self.attack_type} attack...")
                result = run_hypernet_attack(
                    dataset_name=self.dataset_name, 
                    surrogate=surrogate, 
                    victim=victim_wrapped,
                    victim_model=self.victim_model,
                    base_path=self.base_path,
                    **kwargs)
                
                self.wandb.log({
                    "clean_acc": result["clean_acc"],
                    "adv_acc": result["adv_acc"],
                    "total": result["total"],
                })

            # i2i-fd / i2i-naive: Image-to-INR surrogate with simple MLP
            # Similar to i2e but predicts INR weights instead of embeddings
            # Note: Only NFT and NFN are supported because they have the encoder-decoder structure
            if self.attack_type in ("i2i-fd", "i2i-naive"):
                assert self.victim_model in ("nfn", "nft", "dws", "scalegmn"), "i2i attack only supports NFN and NFT victim models (they have encoder-decoder structure with inr2array)"
                # Ensure exp_ckpt_path is set using PathConfig
                if "exp_ckpt_path" not in kwargs or kwargs["exp_ckpt_path"] is None:
                    kwargs["exp_ckpt_path"] = self.path_config.ensure_attack_checkpoint_dir(
                        attack_type=self.attack_type,
                        dataset=self.dataset_name,
                        victim_model=self.victim_model,
                        inr_params=inr_params
                    )

                print(f"Training i2i surrogate for {self.attack_type} attack...")
                # Load victim model and wrap it for i2i attack
                inr_loader = self._build_original_and_inr_loader()
                victim_dict = self._load_victim_model(self.victim_model, self.dataset_name, inr_loader, **kwargs)
                victim_wrapped = VictimWrapper(self.victim_model, victim_dict, device=self.device)
                victim_wrapped.eval()

                surrogate = run_train_i2i_surrogate(
                    dataset_name=self.dataset_name,
                    wandb_manager=self.wandb,
                    victim=victim_wrapped,
                    base_path=self.base_path,
                    **kwargs,
                    type="FD" if self.attack_type == "i2i-fd" else "Naive"
                )
                print(f"Running i2i surrogate attack for {self.attack_type} attack...")
                result = run_i2i_surrogate_attack(
                    dataset_name=self.dataset_name,
                    surrogate=surrogate,
                    victim=victim_wrapped,
                    type="FD" if self.attack_type == "i2i-fd" else "Naive",
                    base_path=self.base_path,
                    **kwargs
                )
                self.wandb.log({
                    "clean_acc": result["clean_acc"],
                    "adv_acc": result["adv_acc"],
                    "total": result["total"],
                })
                return result

            # Surrogate: train or attack (i2e: image-to-embedding)
            # Note: i2e attacks only support NFT victim model (requires embedding stage)
            if self.attack_type in ("i2e-fd", "i2e-naive"):
                assert self.victim_model in ("nft", "inr2vec"), "i2e attack only supports NFT or Inr2Vec victim models"
                # Ensure exp_ckpt_path is set using PathConfig
                if "exp_ckpt_path" not in kwargs or kwargs["exp_ckpt_path"] is None:
                    kwargs["exp_ckpt_path"] = self.path_config.ensure_attack_checkpoint_dir(
                        attack_type=self.attack_type,
                        dataset=self.dataset_name,
                        victim_model=self.victim_model,
                        inr_params=inr_params
                    )
                if self.attack_type.startswith("i2e") and "embedding_path" not in kwargs:
                    kwargs["embedding_path"] = self.path_config.get_embedding_path(
                        model=self.victim_model,
                        dataset=self.dataset_name,
                        inr_config=self.inr_config
                    )

                print(f"Training i2e surrogate for {self.attack_type} attack...")
                # Load victim model and wrap it for i2i attack
                inr_loader = self._build_original_and_inr_loader()
                victim_dict = self._load_victim_model(self.victim_model, self.dataset_name, inr_loader, **kwargs)
                victim_wrapped = VictimWrapper(self.victim_model, victim_dict, device=self.device)
                victim_wrapped.eval()

                surrogate = run_train_i2e_surrogate(
                    dataset_name=self.dataset_name,
                    type="FD" if self.attack_type == "i2e-fd" else "Naive",
                    victim=victim_wrapped,
                    wandb_manager=self.wandb,
                    # victim_model=self.victim_model,
                    base_path=self.base_path,
                    **kwargs,
                )
                return run_i2e_surrogate_attack(
                    dataset_name=self.dataset_name,
                    surrogate=surrogate,
                    victim=victim_wrapped,
                    type="FD" if self.attack_type == "i2e-fd" else "Naive",
                    base_path=self.base_path,

                    **kwargs
                )
            
            raise ValueError(f"Unsupported attack_type for image space: {self.attack_type}")

        # INR-space PGD attack on weight-space features of siren INRs.
        # valid for ("gaussian", "transfer", "e2e", "i2i-hypernet", "i2i-fd", "i2i-naive", "i2e-fd", "i2e-naive")
        # need to train transfer model again. inputs inr and output logit
        elif self.attack_space == "inr":
            if self.attack_type in ('gaussian', 'transfer'):
                # return self._run_inr_perturbation_attack(**kwargs)
                raise NotImplementedError("INR-space gaussian/transfer attack is not implemented yet.")
            elif self.attack_type in ("i2i-hypernet", "i2i-fd", "i2i-naive", "i2e-fd", "i2e-naive"):
                print(kwargs)
                return self._run_inr_pgd_attack(**kwargs)
            else:
                raise ValueError(f"Unsupported attack_type for inr space: {self.attack_type}")
                
        # Embedding-space PGD attack on NFN embeddings (NFT pipeline only).
        elif self.attack_space == "embedding":
            raise NotImplementedError("Embedding-space PGD attack is not implemented yet.")

        else:
            raise ValueError(f"Unsupported attack_space: {self.attack_space}")

    def _run_pgd(self, loader: DataLoader, loss_fn: nn.Module, victim_model: nn.Module, **kwargs: Any) -> Dict[str, Any]:
        plot_dir = os.path.join(self.base_path, "attacks", self.attack_space, self.attack_type, self.dataset_name)
        os.makedirs(plot_dir, exist_ok=True)
        x_advs = []
        for i, batch in enumerate(loader):
            # Expect (x, y) for image / embedding-space PGD.
            # If the batch has extra fields (e.g., params, embeddings), we
            # assume the last element is the label and the first tensor is x.
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                # Label is always the last element
                y = batch[-1]
                # Choose the first tensor-like element as x
                x = None
                for item in batch:
                    if isinstance(item, torch.Tensor):
                        x = item
                        break
                if x is None:
                    raise ValueError("Could not find tensor-valued input in batch for PGD.")
            else:
                raise ValueError("Unexpected batch structure for PGD attack.")

            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            with torch.enable_grad():
                # x_adv = adversary.perturb(x, y)
                x_adv = PGD(
                    x, 
                    loss_fn, 
                    y=y, 
                    model=victim_model,
                    eps=kwargs.get("eps"), 
                    steps=kwargs.get("steps"), 
                    gamma=kwargs.get("gamma"), 
                    norm='linf',
                    randinit=True, 
                    cuda=self.device.type == 'cuda', 
                )
                x_advs.append(x_adv)

            if i % 100 == 0:
                # Visualization only makes sense for image-shaped x.
                if x.dim() == 4 and x.size(1) in (1, 3):
                    fig, axes = plt.subplots(2, 2, figsize=(6, 4 * 2))
                    x_img = (x.permute(0, 2, 3, 1).detach().cpu().numpy() + 1) / 2
                    axes[0, 0].imshow(x_img[0])
                    axes[0, 1].imshow(x_adv[0].detach().cpu().numpy())
                    axes[0, 0].set_title("Original")
                    axes[0, 1].set_title("PGD Perturbed")
                    axes[0, 0].axis("off"), axes[0, 1].axis("off")
                    plt.tight_layout()
                    plt.savefig(os.path.join(plot_dir, f"pgd_{self.dataset_name}_with_eps({kwargs.get('eps')})_{i}.png"))
                    plt.close(fig)
            if x.dim() == 4:
                report, _, _ = assert_within_eps(x, x_adv, kwargs.get("eps"), norm='linf')
                print(report)

        print(f"Generated {len(x_advs)} adversarial samples with eps={kwargs.get('eps')}")
        x_advs = torch.cat(x_advs, dim=0).to(self.device)
        return x_advs


    def _run_make_perturbed_samples(self) -> Dict[str, Any]:
        """
        Legacy helper to only generate perturbed samples (without evaluation).
        For image-space gaussian/transfer, this delegates to the same machinery
        used by `_run_image_perturbation_attack`.
        """
        if self.attack_space == "image":
            if self.attack_type in ("gaussian", "transfer"):
                # Reuse image-space pipeline but only trigger asset generation.
                # Metrics are still returned for convenience.
                return self._run_image_perturbation_attack()
            else:
                raise ValueError(f"Unsupported attack_type for _run_make_perturbed_samples: {self.attack_type}")

        elif self.attack_space in ["inr", "embedding"]:
            raise NotImplementedError("_run_make_perturbed_samples is not implemented for INR/embedding attack spaces.")

        else:
            raise ValueError(f"Unsupported attack_space: {self.attack_space}")
    # ------------------------------
    # Gaussian / Transfer 
    # ------------------------------
    def _run_image_perturbation_attack(
        self,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Common pipeline for gaussian / transfer image-space attacks:
          1) Ensure x_adv / inr_adv exist (generate if needed).
          2) Build a `PerturbedDataset`-backed DataLoader.
          3) Load victim model(s).
          4) Evaluate clean vs adversarial accuracy.
        """
        if self.attack_type not in ("gaussian", "transfer"):
            raise ValueError(f"_run_image_perturbation_attack only supports gaussian/transfer, got: {self.attack_type}")

        dataset_name = self.dataset_name
        victim_model = self.victim_model

        # 1) Ensure adversarial assets exist (generate if missing)
        x_adv_path, inr_adv_dir, inr_adv_prefix = self._ensure_adv_assets(self.attack_type, dataset_name, **kwargs)

        # 2) Build perturbed dataset/loader
        embedding_path = (
            os.path.join(self.base_path, "basemodels", "nft", dataset_name, "inr2array", "embeddings.pt")
            if victim_model == "nft"
            else None
        )
        
        testloader = self._build_perturbed_loader(
            dataset_name=dataset_name,
            x_adv_path=x_adv_path,
            inr_adv_dir=inr_adv_dir,
            embedding_path=embedding_path,
            inr_adv_prefix=inr_adv_prefix,
        )

        # 3) Load victim model(s)
        victim = self._load_victim_model(victim_model, dataset_name, testloader, **kwargs)

        # 4) Get diffusion denoiser if defense is enabled
        denoiser = self.get_diffusion_denoiser()

        # 5) Evaluate clean vs adversarial
        metrics = self._evaluate_on_perturbed_dataset(
            loader=testloader,
            victim=victim,
            denoiser=denoiser,
        )
        return metrics

    def _run_inr_perturbation_attack(
        self,
        eps: float | None = None,
        logging: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Common pipeline for gaussian / transfer INR-space (weight-space) attacks:
          1) Build an INR+image DataLoader.
          2) Load victim model(s).
          3) For each batch: add perturbation to INR weights.
          4) Evaluate clean vs adversarial accuracy.

        Args:
            eps: Perturbation strength (scales noise std for Gaussian, or L_inf bound for transfer).
                 Defaults to 0.3 for MNIST, 0.03 for CIFAR.
            logging: If True, save visualization plots.
            **kwargs: Additional parameters.

        Returns:
            Dict with 'clean_acc', 'adv_acc', 'total', 'eps', 'attack_space'.
        """
        if self.attack_type not in ("gaussian", "transfer"):
            raise ValueError(f"_run_inr_perturbation_attack only supports gaussian/transfer, got: {self.attack_type}")

        # Default eps based on dataset
        if eps is None:
            eps = 0.3 if self.dataset_name == "mnist" else 0.03

        # 1) Build loader over siren params + original images/labels
        inr_loader = self._build_original_and_inr_loader()

        # 2) Load victim model(s)
        victim = self._load_victim_model(self.victim_model, self.dataset_name, inr_loader, **kwargs)

        # Setup logging if enabled
        if logging:
            sidelen = 32 if self.dataset_name == "cifar" else 28
            c_out = 3 if self.dataset_name == "cifar" else 1
            builder = BatchedINRBuilder(
                batch_size=64,
                sidelen=sidelen,
                hidden_features=32,
                hidden_layers=1,
                c_out=c_out,
                steps=5000,
                lr=5e-4,
                amp=True,
                device=self.device,
            )
            plot_dir = os.path.join(self.exp_plot_path, "inr_perturb")
            os.makedirs(plot_dir, exist_ok=True)

        clean_correct = 0
        adv_correct = 0
        total = 0

        # 3) Process each batch
        for i, (params, img, y) in tqdm(enumerate(inr_loader), desc=f"INR {self.attack_type} attack"):
            wsfeat = WeightSpaceFeatures(*params).to(self.device)
            y = y.to(self.device, non_blocking=True)

            # Generate adversarial INR weights
            if self.attack_type == "gaussian":
                # Add Gaussian noise directly to weights and biases
                adv_weights = tuple(
                    w + torch.randn_like(w) * eps for w in wsfeat.weights
                )
                adv_biases = tuple(
                    b + torch.randn_like(b) * eps for b in wsfeat.biases
                )
                adv_wsfeat = WeightSpaceFeatures(adv_weights, adv_biases)

            elif self.attack_type == "transfer":
                # Transfer attack in INR space requires a pre-trained surrogate model
                # that operates on weight-space features. For now, we use a simple
                # random perturbation with L_inf clipping as a placeholder.
                # A proper transfer attack would use a trained surrogate to generate
                # adversarial perturbations.
                delta_weights = tuple(
                    torch.clamp(torch.randn_like(w) * eps, -eps, eps) for w in wsfeat.weights
                )
                delta_biases = tuple(
                    torch.clamp(torch.randn_like(b) * eps, -eps, eps) for b in wsfeat.biases
                )
                adv_weights = tuple(w + dw for w, dw in zip(wsfeat.weights, delta_weights))
                adv_biases = tuple(b + db for b, db in zip(wsfeat.biases, delta_biases))
                adv_wsfeat = WeightSpaceFeatures(adv_weights, adv_biases)

            # if self.attack_type in ["gaussian", "transfer"]:
            #     raise NotImplementedError("INR-space PGD attack is not completely implemented yet. Need to elaborate it.")
            # 4) Evaluate clean and adversarial predictions
            with torch.no_grad():
                if self.victim_model == "nfn":
                    model = victim["nfnet"]
                    clean_logits = model(wsfeat)
                    adv_logits = model(adv_wsfeat)

                elif self.victim_model == "nft":
                    nfnet: AutoEncoder = victim["nfnet"]
                    clf: nn.Module = victim["clf"]
                    # INR -> embedding -> logits
                    clean_emb = nfnet.encode(wsfeat)
                    adv_emb = nfnet.encode(adv_wsfeat)
                    clean_logits = clf(clean_emb.view(clean_emb.shape[0], 16, 256))
                    adv_logits = clf(adv_emb.view(adv_emb.shape[0], 16, 256))

                elif self.victim_model == "dws":
                    dws_model = victim["dws"]
                    # Convert WeightSpaceFeatures to DWS format (transpose + feature dim)
                    clean_weights_dws, clean_biases_dws = wsfeat_to_dws(wsfeat)
                    clean_logits = dws_model((clean_weights_dws, clean_biases_dws))

                    adv_weights_dws, adv_biases_dws = wsfeat_to_dws(adv_wsfeat)
                    adv_logits = dws_model((adv_weights_dws, adv_biases_dws))

                elif self.victim_model == "scalegmn":
                    # ScaleGMN requires graph conversion
                    scalegmn_config = victim.get("config", {})
                    batch_params = get_scalegmn_batch_params(scalegmn_config)

                    clean_batch = wsfeat_to_pyg_batch(wsfeat, **batch_params)
                    adv_batch = wsfeat_to_pyg_batch(adv_wsfeat, **batch_params)

                    clean_batch = clean_batch.to(self.device)
                    adv_batch = adv_batch.to(self.device)

                    clean_logits = victim["scalegmn"](clean_batch)
                    adv_logits = victim["scalegmn"](adv_batch)

                else:
                    raise ValueError(f"Unsupported victim_model: {self.victim_model}")

                clean_pred = clean_logits.argmax(dim=1)
                adv_pred = adv_logits.argmax(dim=1)

                clean_correct += (clean_pred == y).sum().item()
                adv_correct += (adv_pred == y).sum().item()
                total += y.numel()

            # Visualization for debugging
            if logging and i % 10 == 0:
                adv_img = builder.build_img_from_wts_and_bs(
                    wts_and_bs=adv_wsfeat.to("cpu"), if_wsfeat=True
                ).detach().cpu()
                img_clean = (img.permute(0, 2, 3, 1).detach().cpu() + 1.0) / 2.0

                fig, axes = plt.subplots(2, 2, figsize=(10, 10))
                for j in range(min(2, img_clean.shape[0])):
                    axes[j, 0].imshow(img_clean[j])
                    axes[j, 0].set_title("Clean image")
                    axes[j, 1].imshow(adv_img[j])
                    axes[j, 1].set_title(f"Recon from {self.attack_type} perturbed INR")
                    axes[j, 0].axis("off")
                    axes[j, 1].axis("off")
                plt.tight_layout()
                plt.savefig(os.path.join(plot_dir, f"batch_{i}.png"))
                plt.close(fig)

        return {
            "clean_acc": clean_correct / max(total, 1),
            "adv_acc": adv_correct / max(total, 1),
            "total": total,
            "eps": eps,
            "attack_space": "inr",
            "attack_type": self.attack_type,
        }

    def _ensure_adv_assets(
        self,
        variant: str,
        dataset_name: str,
        **kwargs: Any,
    ) -> Tuple[str, str, str]:
        """
        Returns (x_adv_path, inr_adv_dir, inr_adv_prefix).
        Generates assets if missing, delegating to the existing attack generators.

        NOTE: This is wired to the current paths / filenames used in:
          - attacks/gaussian_perturb/make_gaussian_perturbed_samples.py
          - attacks/transfer/make_transfer_perturbed_samples.py
        """
        # Get INR architecture params for INR-config-aware paths
        inr_params = self.path_config.get_inr_architecture_params(self.inr_config)
        hidden_features = inr_params["hidden_features"]
        hidden_layers = inr_params["hidden_layers"]
        first_omega_0 = inr_params["first_omega_0"]   
        hidden_omega_0 = inr_params["hidden_omega_0"]   

        # Add INR config suffix to paths if using non-default INR config
        inr_suffix = ""
        if self.inr_config is not None:
            depth = getattr(self.inr_config, 'depth', None) or self.inr_config.get('depth', None)
            width = getattr(self.inr_config, 'width', None) or self.inr_config.get('width', None)
            scale = getattr(self.inr_config, 'scale', None) or self.inr_config.get('scale', None)
            if depth is not None and width is not None and scale is not None:
                inr_suffix = f"/inr_d{depth}_w{width}_s{scale}"

        if variant == "gaussian":
            # See make_gaussian_perturbed_samples.py
            orig_eps_pixel = 0.3 if dataset_name == "mnist" else 0.03
            eps_pixel = kwargs.get('steps', orig_eps_pixel)
            steps = kwargs.get('steps', 20)
            norm = kwargs.get('norm', 'linf')

            eps_pixel_scaled = eps_pixel * 2.0

            if eps_pixel != orig_eps_pixel or steps != 20 or norm != 'linf': # attack ablation
                x_adv_dir = os.path.join(self.base_path, "attacks", "gaussian", dataset_name + inr_suffix, f"eps_{eps_pixel}_steps_{steps}_norm_{norm}")
                inr_adv_dir = x_adv_dir
                x_adv_path = os.path.join(x_adv_dir, f"x_adv.pt")
                inr_adv_prefix = f"inr_adv"

            else:
                x_adv_dir = os.path.join(self.base_path, "attacks", "gaussian", dataset_name + inr_suffix)
                inr_adv_dir = x_adv_dir
                x_adv_path = os.path.join(x_adv_dir, f"x_adv_{eps_pixel_scaled}.pt")
                inr_adv_prefix = f"inr_adv_{eps_pixel_scaled}"

            need_make = not (os.path.exists(x_adv_path) and self._dir_has_files(inr_adv_dir, prefix=inr_adv_prefix))
            if need_make:
                os.makedirs(inr_adv_dir, exist_ok=True)
                x_adv_dir, inr_adv_dir, inr_adv_prefix = make_gaussian(
                    dataset_name,
                    hidden_features=hidden_features,
                    hidden_layers=hidden_layers,
                    first_omega_0=first_omega_0,
                    hidden_omega_0=hidden_omega_0,
                    out_dir=inr_adv_dir,
                    base_path=self.base_path,
                )
                # Update x_adv_path from the returned directory and prefix
                x_adv_path = os.path.join(x_adv_dir, inr_adv_prefix.replace("inr_adv_", "x_adv_") + ".pt")

        if variant == "transfer":
            orig_eps_pixel = 0.3 if dataset_name == "mnist" else 0.03
            eps_pixel = kwargs.get('eps', orig_eps_pixel)
            steps = kwargs.get('steps', 20)
            norm = kwargs.get('norm', 'linf')

            eps_pixel_scaled = eps_pixel * 2.0 # because input image is scaled to [-1, 1]
            
            transfer_dir = os.path.join(self.base_path, "attacks", "transfer", dataset_name)
            inr_adv_dir = transfer_dir  # files are named inr_adv_{eps_scaled}_{idx}.pt

            if eps_pixel != orig_eps_pixel or steps != 20 or norm != 'linf': # attack ablation
                sidelen = 32 if dataset_name == "cifar" else 28
                c_out = 3 if dataset_name == "cifar" else 1
                if norm == 'l2':
                    eps_pixel = math.sqrt(sidelen * sidelen * c_out) * eps_pixel_scaled
                elif norm == 'l1':
                    eps_pixel = sidelen * sidelen * c_out * eps_pixel_scaled
                elif norm == 'linf':
                    eps_pixel = eps_pixel_scaled
                x_adv_dir = os.path.join(transfer_dir, f"eps_{eps_pixel}_steps_{steps}_norm_{norm}") # , f"x_adv.pt")
                x_adv_name = f"x_adv.pt"
                inr_adv_prefix = f"inr_adv"
            else:   
                x_adv_dir = transfer_dir
                x_adv_name = f"x_adv_{eps_pixel_scaled}.pt"
                inr_adv_prefix = f"inr_adv_{eps_pixel_scaled}"

            need_train = not os.path.exists(transfer_dir)
            need_make = not (
                os.path.exists(x_adv_dir)
                and self._dir_has_files(x_adv_dir, prefix=inr_adv_prefix)
            )
            os.makedirs(x_adv_dir, exist_ok=True)
            os.makedirs(transfer_dir, exist_ok=True)
            transfer_model = train_transfer_model(dataset_name, base_path=self.base_path, need_train=need_train)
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
                                                                       base_path=self.base_path
                                                                       )
                # Update x_adv_path from the returned directory and prefix
            x_adv_path = os.path.join(x_adv_dir, inr_adv_prefix.replace("inr_adv", "x_adv") + ".pt")
        # raise ValueError(f"Unknown variant for _ensure_adv_assets: {variant}")

        return x_adv_path, x_adv_dir, inr_adv_prefix


    # def _build_original_loader(
    #     self,
    # ) -> DataLoader:
    #     _, testloader = load_data(self.dataset_name, )
    #     return testloader

    def _build_original_and_inr_loader(
        self,
    ) -> DataLoader:

        dset = SirenAndOriginalDataset(siren_path=self.get_siren_path(), 
                                       siren_prefix="randinit_smaller", 
                                       data_path=os.path.join(self.base_path, "raw"),
                                       split="test",
                                       split_points=[45000, 50000] if self.dataset_name == "cifar" else [55000, 60000],
                                       )
        return DataLoader(dset, batch_size=64, shuffle=False, num_workers=8, drop_last=False)

    def _build_original_and_inr_and_embedding_loader(
        self,
    ) -> DataLoader:
        siren_path = self.get_siren_path()
        embedding_path = os.path.join(self.base_path, "basemodels", self.victim_model, self.dataset_name, "inr2array", "embeddings.pt") if self.victim_model == "nft" else None
        x_adv_path = os.path.join(self.base_path, "attacks", self.attack_type, self.dataset_name, "x_adv_0.6.pt")
        inr_adv_path = os.path.join(self.base_path, "attacks", self.attack_type, self.dataset_name, "inr_adv_0.6")

        dset = PerturbedDataset(
            siren_path=siren_path,
            siren_prefix="randinit_smaller",
            data_path=os.path.join(self.base_path, "raw"),
            embedding_path=embedding_path,
            split="test",
            split_points=[45000, 50000] if self.dataset_name == "cifar" else [55000, 60000],
            x_adv_path=x_adv_path,
            inr_adv_path=inr_adv_path,
        )
        return DataLoader(dset, batch_size=64, shuffle=False, num_workers=8, drop_last=False)

    def _build_perturbed_loader(
        self,
        dataset_name: str,
        x_adv_path: str,
        inr_adv_dir: str,
        embedding_path: Optional[str] = None,
        inr_adv_prefix: Optional[str] = None,
    ) -> DataLoader:
        """
        Build a DataLoader backed by `PerturbedDataset`, which returns:
          (x, inr, embedding, y, x_adv, inr_adv)
        compatible with `_evaluate_on_perturbed_dataset`.
        """
        # Use custom siren path if set, otherwise use default
        if self.custom_siren_path and dataset_name == self.dataset_name:
            siren_path = self.custom_siren_path
        else:
            siren_path = os.path.join(self.base_path, "sirens", f"siren_{dataset_name}_wts")
        if inr_adv_prefix is None:
            inr_adv_prefix = "inr_adv"

        dset = PerturbedDataset(
            siren_path=siren_path,
            siren_prefix="randinit_smaller",
            data_path=os.path.join(self.base_path, "raw"),
            embedding_path=embedding_path,
            split="test",  # Adversarial samples are generated only for test set
            split_points=[45000, 50000] if dataset_name == "cifar" else [55000, 60000],
            x_adv_path=x_adv_path,
            inr_adv_path=inr_adv_dir,
            inr_adv_prefix=inr_adv_prefix,
        )
        return DataLoader(dset, batch_size=128, shuffle=False, num_workers=8, drop_last=False)

    # ------------------------------
    # Victim model loaders
    # ------------------------------
    def _load_victim_model(
        self,
        victim_model: str,
        dataset_name: str,
        testloader: DataLoader,
        load_state: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        
        if victim_model == "nft":
            # NFN autoencoder for embeddings + Transformer classifier
            # Use INR-config-aware paths - load saved Hydra config from model directory
            # cfg_path = self.path_config.get_hydra_config(
            #     model="nft", dataset=dataset_name, subdir="inr2array", inr_config=self.inr_config
            # )
            # cfg = load_config(cfg_path)
            config_path = os.path.join(SRC_DIR, "basemodels", "configs", f"inr2array_{dataset_name}.yaml") 

            # Load config
            with open(config_path, 'r') as f:
                cfg = yaml.safe_load(f)

            cfg['inr_config'] = {
                'hidden_layers': kwargs["inr_hidden_layers"],
                'hidden_features': kwargs["inr_hidden_features"],
                'first_omega_0': kwargs["inr_first_omega_0"],
                'hidden_omega_0': kwargs["inr_hidden_omega_0"],
            }
            
            first_batch = next(iter(testloader))
            # Find the first tuple/list in the batch that corresponds to siren params.
            ws_src = None
            if isinstance(first_batch, (list, tuple)):
                for item in first_batch:
                    if isinstance(item, (list, tuple)):
                        ws_src = item
                        break
            if ws_src is None:
                raise ValueError("Could not infer WeightSpaceFeatures source from batch for NFT victim.")
            spec = network_spec_from_wsfeat(WeightSpaceFeatures(*ws_src).to("cpu"), set_all_dims=True)

            # Extract model config - handle both old Hydra format (nested pool_cls in model)
            # and new format (pool_cls at top level)
            # Force conversion to plain dict (cfg might be DictConfig which doesn't have .pop())
            model_cfg = dict(cfg.get('model', {})) if cfg.get('model') else {}
            # pool_cls can be nested in model (old Hydra format) or at top level (new format)
            pool_cfg_raw = model_cfg.pop('pool_cls', None) or cfg.get('pool_cls', None)
            # Convert to plain dict and remove Hydra-specific keys
            if pool_cfg_raw is not None:
                pool_cfg = dict(pool_cfg_raw) if hasattr(pool_cfg_raw, 'items') else {}
                pool_cfg.pop('_target_', None)
                pool_cfg.pop('_partial_', None)
            else:
                pool_cfg = {}
            model_cfg.pop('_target_', None)
            # Fix config inconsistency: spatial=True requires reduce=False
            if model_cfg.get('spatial', False) and pool_cfg.get('reduce', False):
                pool_cfg['reduce'] = False

            nfnet = AutoEncoder(model_cfg,
                                spec,
                                dset_data_type=dataset_name,
                                pool_cls=partial(PerceiverPooling, **pool_cfg) if pool_cfg else None
                                ).to(self.device)

            clf = TransformerClassifier().to(self.device)
            if load_state:
                nfnet_ckpt = self.path_config.get_inr2array_checkpoint(model="nft", dataset=dataset_name, inr_config=self.inr_config)
                nfnet.load_state_dict(torch.load(nfnet_ckpt, weights_only=False))
                nfnet.eval()

                clf_ckpt = self.path_config.get_classifier_checkpoint(model="nft", dataset=dataset_name, inr_config=self.inr_config)
                clf.load_state_dict(torch.load(clf_ckpt, weights_only=False)['clf'])
                clf.eval()
            else:
                nfnet.train()
                clf.train()


            return {"nfnet": nfnet, "clf": clf}

        if victim_model == "nfn":

            # Use INR-config-aware paths
            # cfg_path = self.path_config.get_hydra_config(
            #     model="nfn", dataset=dataset_name, inr_config=self.inr_config
            # )
            config_path = os.path.join(SRC_DIR, "basemodels", "configs", f"nfn.yaml") 

            cfg = load_config(config_path)
            first_batch = next(iter(testloader))
            ws_src = None
            if isinstance(first_batch, (list, tuple)):
                for item in first_batch:
                    if isinstance(item, (list, tuple)):
                        ws_src = item
                        break
            if ws_src is None:
                raise ValueError("Could not infer WeightSpaceFeatures source from batch for NFN victim.")
            spec = network_spec_from_wsfeat(WeightSpaceFeatures(*ws_src).to("cpu"), set_all_dims=True)

            # Extract NFN config and create model
            nfnet_cfg = cfg.get('nfnet', {})
            hchannels = nfnet_cfg.get('hchannels', [512, 512, 512])
            mode = nfnet_cfg.get('mode', 'NP')

            # Create head_cls factory (handle both 'head' and 'head_cls' keys for compatibility)
            head_cfg = nfnet_cfg.get('head_cls', nfnet_cfg.get('head', {}))
            from basemodels.utils.nfn.models import MlpHead
            head_cls = partial(
                MlpHead,
                num_out=head_cfg.get('num_out', 10),
                dropout=head_cfg.get('dropout', 0.5),
                lnorm=head_cfg.get('lnorm', False),
                sigmoid=head_cfg.get('sigmoid', False),
                pool_mode=mode,
            )

            # Create inp_enc_cls factory (handle both 'inp_enc' and 'inp_enc_cls' keys)
            inp_enc_cfg = nfnet_cfg.get('inp_enc_cls', nfnet_cfg.get('inp_enc', None))
            from basemodels.utils.nfn.nfn.layers import GaussianFourierFeatureTransform, IOSinusoidalEncoding
            inp_enc_cls = partial(
                GaussianFourierFeatureTransform,
                mapping_size=inp_enc_cfg.get('mapping_size', 128) if inp_enc_cfg else 128,
                scale=inp_enc_cfg.get('scale', 10) if inp_enc_cfg else 10,
            ) if inp_enc_cfg else None

            # Create pos_enc_cls factory (handle both 'pos_enc' and 'pos_enc_cls' keys)
            pos_enc_cfg = nfnet_cfg.get('pos_enc_cls', nfnet_cfg.get('pos_enc', None))
            pos_enc_cls = partial(
                IOSinusoidalEncoding,
                max_freq=pos_enc_cfg.get('max_freq', 10) if pos_enc_cfg else 10,
                num_bands=pos_enc_cfg.get('num_bands', 6) if pos_enc_cfg else 6,
            ) if pos_enc_cfg else None

            nfnet = InvariantNFN(
                network_spec=spec,
                hchannels=hchannels,
                head_cls=head_cls,
                mode=mode,
                feature_dropout=nfnet_cfg.get('feature_dropout', 0.0),
                normalize=nfnet_cfg.get('normalize', False),
                lnorm=nfnet_cfg.get('lnorm', None),
                append_stats=nfnet_cfg.get('append_stats', False),
                inp_enc_cls=inp_enc_cls,
                pos_enc_cls=pos_enc_cls,
            ).to(self.device)
            if load_state:
                nfn_ckpt = self.path_config.get_basemodel_checkpoint(model="nfn", dataset=dataset_name, inr_config=self.inr_config)
                state = torch.load(nfn_ckpt, weights_only=False)
                state_dict = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
                nfnet.load_state_dict(state_dict)
                nfnet.eval()
            else:
                nfnet.train()
            return {"nfnet": nfnet}

        if victim_model == "scalegmn":
            # Load ScaleGMN model
            from basemodels.utils.scalegmn.scalegmn.models import ScaleGMN

            # Map dataset name to config directory
            config_dir_map = {
                "mnist": "mnist_cls",
                "fashion": "fashion_cls",
                "cifar": "cifar_cls",
            }
            config_dir = config_dir_map.get(dataset_name, f"{dataset_name}_cls")
            config_path = os.path.join(SRC_DIR, "basemodels", "configs", f"scalegmn_{dataset_name}.yaml")

            # Load config
            with open(config_path, 'r') as f:
                conf = yaml.safe_load(f)
            from basemodels.utils.scalegmn.utils.helpers import update_common_args

            # Set layer_layout from config
            if self.inr_config is not None:
                # layer_layout is [input_dim, hidden_widths..., output_dim]
                # For SIREN: [2, width, width, ..., 1] with depth hidden layers
                layer_layout = [2] + [self.inr_config.width] * (self.inr_config.depth + 1) + [1 if dataset_name != 'cifar' else 3]
                conf['data']['layer_layout'] = layer_layout

            conf['scalegmn_args']['layer_layout'] = conf['data'].get('layer_layout', [2, 32, 32, 1])

            conf = update_common_args(conf)

            # Create model
            model = ScaleGMN(conf['scalegmn_args']).to(self.device)

            if load_state:
                # Load checkpoint - use INR-config-aware path
                ckpt_path = self.path_config.get_basemodel_checkpoint(
                    model="scalegmn", dataset=dataset_name, inr_config=self.inr_config
                )
                if os.path.exists(ckpt_path):
                    state_dict = torch.load(ckpt_path, weights_only=False, map_location=self.device)
                    model.load_state_dict(state_dict)
                    print(f"Loaded ScaleGMN checkpoint from {ckpt_path}")
                else:
                    print(f"Warning: ScaleGMN checkpoint not found at {ckpt_path}")

                model.eval()
            else:
                model.train()
            return {"scalegmn": model, "config": conf}

        if victim_model == "mwt":
            # Load MWT model components
            from basemodels.utils.mwt.wt import WT
            from basemodels.utils.mwt.siren_model import SirenModel
            from basemodels.utils.mwt.meta_sgd import MetaSGD

            # MWT dataset name mapping
            mwt_dataset_map = {
                "mnist": "mnist",
                "fashion": "fashionmnist",
                "cifar": "cifar10",
            }
            mwt_dataset = mwt_dataset_map.get(dataset_name, dataset_name)

            # MWT config based on dataset
            mwt_config = {
                "mnist": {"siren_dim": [128, 128, 128, 128], "color_channels": 1, "class_count": 10, "dim": 128, "classifier_depth": 10, "mlp_mult": 1, "modulation_scale": 500},
                "fashionmnist": {"siren_dim": [128, 128, 128, 128], "color_channels": 1, "class_count": 10, "dim": 128, "classifier_depth": 10, "mlp_mult": 1, "modulation_scale": 500},
                "cifar10": {"siren_dim": [128, 128, 128, 128], "color_channels": 3, "class_count": 10, "dim": 128, "classifier_depth": 10, "mlp_mult": 1, "modulation_scale": 500},
            }
            conf = mwt_config.get(mwt_dataset, mwt_config["mnist"])
            conf['nfn_channels'] = [conf['dim']] * conf['classifier_depth']
            conf['model'] = 'WT'

            # Create SIREN model
            is_3d = False
            siren_rgb = SirenModel(
                ch_in=2,
                ch_hiddens=conf['siren_dim'],
                ch_out=conf['color_channels'],
                omega=10.0
            ).to(self.device)

            PI = siren_rgb.pass_indices.shape[0]

            # Create MetaSGD
            meta_sgd_conf = {'inner_steps': 6, 'modulation_scale': 500, 'shared_lr': False}
            meta_sgd = MetaSGD(meta_sgd_conf, PI).to(self.device)

            # Create WT classifier
            D = conf['siren_dim'][1]
            classifier = WT(dim=D, conf=conf).to(self.device)

            if load_state:
                # Load checkpoint
                checkpoint_dir = os.path.join(self.base_path, "MWT", mwt_dataset, "checkpoints")
                checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "*.pt"))
                if checkpoint_files:
                    # Get latest checkpoint
                    latest_ckpt = max(checkpoint_files, key=os.path.getmtime)
                    checkpoint = torch.load(latest_ckpt, weights_only=False, map_location=self.device)
                    siren_rgb.load_state_dict(checkpoint['siren_rgb'])
                    classifier.load_state_dict(checkpoint['classifier'])
                    meta_sgd.load_state_dict(checkpoint['meta_sgd'])
                    print(f"Loaded MWT checkpoint from {latest_ckpt}")
                else:
                    print(f"Warning: MWT checkpoint not found in {checkpoint_dir}")

                siren_rgb.eval()
                classifier.eval()
            else:
                siren_rgb.train()
                classifier.train()
                meta_sgd.train()
            return {
                "siren_rgb": siren_rgb,
                "classifier": classifier,
                "meta_sgd": meta_sgd,
                "PI": PI,
                "config": conf
            }

        if victim_model == "dws":
            # Add DWSNets to path
            dws_path = os.path.join(self.base_path, "src", "basemodels", "dws")
            if dws_path not in sys.path:
                sys.path.insert(0, dws_path)

            # Load DWS config
            config_path = os.path.join(SRC_DIR, "basemodels", "configs", f"dws.yaml")

            # Load config
            with open(config_path, 'r') as f:
                conf = yaml.safe_load(f)

            # Get weight shapes from first batch
            first_batch = next(iter(testloader))

            if len(first_batch) == 6:
                params = first_batch[1]
            elif len(first_batch) == 3:
                params = first_batch[0]
            else:
                raise ValueError("Unexpected batch format for DWS victim model.")
            # img, params, embedding, data_label, x_adv, perturbed = first_batch
            # params, img, data_label
            weights, biases = params
            weight_shapes = tuple(w.permute(0, 1, 3, 2).shape[2:] for w in weights)
            bias_shapes = tuple([b.shape[-1]] for b in biases)

            model = DWSModelForClassification(
                weight_shapes=weight_shapes,
                bias_shapes=bias_shapes,
                input_features=1,
                hidden_dim=conf['dim_hidden'],
                n_hidden=conf['n_hidden'],
                n_classes=10,
                reduction="max",
                n_fc_layers=conf['n_fc_layers'],
                set_layer="sab",
                n_out_fc=conf['n_out_fc'],
                dropout_rate=conf['do_rate'],
                bn=conf['add_bn'],
                diagonal=conf['diagonal'],
            ).to(self.device)

            if load_state:
                # Use INR-config-aware checkpoint path
                ckpt_path = self.path_config.get_basemodel_checkpoint(
                    model="dws", dataset=dataset_name, inr_config=self.inr_config, extra_aug=kwargs.get("extra_aug", 0)
                )
                if os.path.exists(ckpt_path):
                    state_dict = torch.load(ckpt_path, weights_only=False, map_location=self.device)
                    model.load_state_dict(state_dict)
                    print(f"Loaded DWS checkpoint from {ckpt_path}")
                else:
                    print(f"Warning: DWS checkpoint not found at {ckpt_path}")

                model.eval()
            else: 
                model.train()
            return {"dws": model, "config": {}, "weight_shapes": weight_shapes, "bias_shapes": bias_shapes}

        raise ValueError(f"Unsupported victim_model: {victim_model}")

    # ------------------------------
    # Evaluation on perturbed dataset (shared for gaussian/transfer)
    # ------------------------------
    def _evaluate_on_perturbed_dataset(
        self,
        loader: DataLoader,
        victim: Dict[str, Any],
        denoiser: Optional[DiffusionDenoiser] = None,
    ) -> Dict[str, Any]:
        side = 32 if self.dataset_name == "cifar" else 28
        c_out = 3 if self.dataset_name == "cifar" else 1
        # Get INR architecture params from config
        inr_params = self.path_config.get_inr_architecture_params(self.inr_config)
        builder = BatchedINRBuilder(
            batch_size=64,
            sidelen=side,
            hidden_features=inr_params["hidden_features"],
            hidden_layers=inr_params["hidden_layers"],
            c_out=c_out,
            steps=5000,
            lr=5e-4,
            amp=True,
            device=self.device,
        )

        # Check if we're using diffusion defense with refit mode
        diffusion_refit_mode = (
            denoiser is not None and
            self.defense_enabled and
            self.defense_type == "diffusion" and
            self.defense_params.get("mode", "denoise_only") == "refit"
        )
        if diffusion_refit_mode:
            print("  Using diffusion defense with refit mode")
        # if self.attack_space == "embedding":
        # assert self.victim_model == "nft"
        # with torch.no_grad():
        #     for batch in loader:
        #         x, _, embedding, y, x_adv, _ = batch
        #         x = x.to(self.device, non_blocking=True)
        #         x_adv = x_adv.to(self.device, non_blocking=True)
        #         y = y.to(self.device, non_blocking=True)
        #         embedding = embedding.to(self.device, non_blocking=True)
        #         clean_logits = victim["clf"](embedding.view(x.shape[0], 16, 256))


        clean_correct = 0
        adv_correct = 0
        total = 0

        if self.victim_model == "nfn":
            nfnet: InvariantNFN = victim["nfnet"]
            with torch.no_grad():
                for batch in loader:
                    # (x, inr, embedding, y, x_adv, inr_adv)
                    x, inr, _, y, x_adv, inr_adv = batch
                    x = x.to(self.device, non_blocking=True)
                    x_adv = x_adv.to(self.device, non_blocking=True)
                    y = y.to(self.device, non_blocking=True)
                    # Move nested INR tensors to device
                    inr = tuple([[t.to(self.device) for t in j] for j in inr])
                    inr_adv = tuple([[t.to(self.device) for t in j] for j in inr_adv])

                    # Use pre-computed INRs instead of rebuilding from images
                    clean_logits = nfnet(WeightSpaceFeatures(*inr))

                    # Apply diffusion defense if enabled (refit mode)
                    if diffusion_refit_mode:
                        # Denoise adversarial image and refit INR
                        # x_adv_normalized = x_adv * 2 - 1  # Convert to [-1, 1] for denoiser
                        x_denoised = denoiser(x_adv)
                        # x_denoised = (x_denoised + 1) / 2  # Convert back to [0, 1]
                        # Refit INR from denoised image
                        wts_and_bs, _ = builder.build_wts_and_bs_from_img(x_denoised)
                        adv_logits = nfnet(WeightSpaceFeatures(*wts_and_bs))
                    else:
                        adv_logits = nfnet(WeightSpaceFeatures(*inr_adv))

                    clean_pred = clean_logits.argmax(dim=1)
                    adv_pred = adv_logits.argmax(dim=1)
                    clean_correct += (clean_pred == y).sum().item()
                    adv_correct += (adv_pred == y).sum().item()
                    total += y.numel()

        elif self.victim_model == "nft":
            nfnet: AutoEncoder = victim["nfnet"]
            clf: nn.Module = victim["clf"]
            with torch.no_grad():
                for batch in loader:
                    x, inr, embedding, y, x_adv, inr_adv = batch
                    x = x.to(self.device, non_blocking=True)
                    x_adv = x_adv.to(self.device, non_blocking=True)
                    y = y.to(self.device, non_blocking=True)
                    embedding = embedding.to(self.device, non_blocking=True)
                    # Move nested INR tensors to device
                    inr = tuple([[t.to(self.device) for t in j] for j in inr])
                    inr_adv = tuple([[t.to(self.device) for t in j] for j in inr_adv])

                    # clean
                    clean_logits = clf(embedding.view(x.shape[0], 16, 256))
                    clean_pred = clean_logits.argmax(dim=1)

                    # Apply diffusion defense if enabled (refit mode)
                    if diffusion_refit_mode:
                        # Denoise adversarial image and refit INR
                        # x_adv_normalized = x_adv * 2 - 1  # Convert to [-1, 1] for denoiser
                        x_denoised = denoiser(x_adv)
                        # x_denoised = (x_denoised + 1) / 2  # Convert back to [0, 1]
                        # Build embedding from denoised image via INR refit
                        adv_embedding = builder.build_embeddings(x_denoised, nfnet=nfnet)
                    else:
                        # adv - use pre-computed perturbed INR
                        adv_embedding = builder.build_embeddings_from_wts_and_bs(wts_and_bs=inr_adv, nfnet=nfnet)

                    adv_logits = clf(adv_embedding.view(x.shape[0], 16, 256))
                    adv_pred = adv_logits.argmax(dim=1)

                    clean_correct += (clean_pred == y).sum().item()
                    adv_correct += (adv_pred == y).sum().item()
                    total += y.numel()

        elif self.victim_model == "scalegmn":
            # ScaleGMN uses torch_geometric batch format
            model = victim["scalegmn"]
            conf = victim["config"]

            # Get batch params from config
            batch_params = get_scalegmn_batch_params(conf)

            with torch.no_grad():
                for batch in loader:
                    # (x, inr, embedding, y, x_adv, inr_adv)
                    x, inr, _, y, x_adv, inr_adv = batch
                    x_adv = x_adv.to(self.device, non_blocking=True)
                    y = y.to(self.device, non_blocking=True)

                    # Move nested INR tensors to device
                    inr = tuple([[t.to(self.device) for t in j] for j in inr])
                    inr_adv = tuple([[t.to(self.device) for t in j] for j in inr_adv])

                    # Convert to WeightSpaceFeatures
                    clean_wsfeat = WeightSpaceFeatures(*inr)

                    # Apply diffusion defense if enabled (refit mode)
                    if diffusion_refit_mode:
                        # Denoise adversarial image and refit INR
                        x_adv_normalized = x_adv * 2 - 1  # Convert to [-1, 1] for denoiser
                        x_denoised = denoiser(x_adv_normalized)
                        x_denoised = (x_denoised + 1) / 2  # Convert back to [0, 1]
                        # Refit INR from denoised image
                        adv_wsfeat = builder.build_wts_and_bs_from_img(x_denoised)
                    else:
                        adv_wsfeat = WeightSpaceFeatures(*inr_adv)

                    # Convert to PyG batch format
                    clean_batch = wsfeat_to_pyg_batch(clean_wsfeat, **batch_params)
                    adv_batch = wsfeat_to_pyg_batch(adv_wsfeat, **batch_params)

                    clean_batch = clean_batch.to(self.device)
                    adv_batch = adv_batch.to(self.device)

                    # Forward through ScaleGMN
                    clean_logits = model(clean_batch)
                    adv_logits = model(adv_batch)

                    clean_pred = clean_logits.argmax(dim=1)
                    adv_pred = adv_logits.argmax(dim=1)
                    clean_correct += (clean_pred == y).sum().item()
                    adv_correct += (adv_pred == y).sum().item()
                    total += y.numel()

        elif self.victim_model == "mwt":
            # MWT processes images end-to-end with inner loop SIREN fitting
            from basemodels.utils.mwt.train import forward as mwt_forward
            from basemodels.utils.mwt.validation import validation
            from basemodels.utils.mwt.util import get_mgrid
            from einops import rearrange

            siren_rgb = victim["siren_rgb"]
            classifier = victim["classifier"]
            meta_sgd = victim["meta_sgd"]
            PI = victim["PI"]
            conf = victim["config"]

            # MWT config for forward pass
            mwt_conf = {
                'inner_steps': 6,
                'is_3d': False,
                'color_channels': conf['color_channels'],
                'sample_size': side * side,
                'cls_loss_weight': 0.0,  # Inference mode
            }

            # with torch.no_grad():
            for batch in tqdm(loader, desc="MWT Evaluation"):
                x, _, _, y, x_adv, _ = batch
                x = x.to(self.device, non_blocking=True)
                x_adv = x_adv.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)

                # Clean forward pass
                clean_logits, _, _ = mwt_forward(
                    conf=mwt_conf,
                    image=x,
                    preview_dict=None,
                    build_graph=False,
                    device=self.device,
                    PI=PI,
                    siren_rgb=siren_rgb,
                    classifier=classifier,
                    meta_sgd=meta_sgd,
                )

                # Apply diffusion defense if enabled (for MWT, just denoise image)
                if diffusion_refit_mode:
                    x_adv_normalized = x_adv * 2 - 1  # Convert to [-1, 1] for denoiser
                    x_adv = denoiser(x_adv_normalized)
                    x_adv = (x_adv + 1) / 2  # Convert back to [0, 1]

                # Adversarial forward pass
                adv_logits, _, _ = mwt_forward(
                    conf=mwt_conf,
                    image=x_adv,
                    preview_dict=None,
                    build_graph=False,
                    device=self.device,
                    PI=PI,
                    siren_rgb=siren_rgb,
                    classifier=classifier,
                    meta_sgd=meta_sgd,
                    eval_mode=True
                )

                clean_pred = clean_logits.argmax(dim=1)
                adv_pred = adv_logits.argmax(dim=1)
                clean_correct += (clean_pred == y).sum().item()
                adv_correct += (adv_pred == y).sum().item()
                total += y.numel()

        elif self.victim_model == "dws":
            # DWS processes INR weights directly
            model = victim["dws"]
            with torch.no_grad():
                for batch in tqdm(loader, desc="DWS Evaluation"):
                    x, inr, _, y, x_adv, inr_adv = batch
                    x_adv = x_adv.to(self.device, non_blocking=True)
                    y = y.to(self.device, non_blocking=True)

                    # Move INR tensors to device and convert to WeightSpaceFeatures
                    inr = tuple([[t.to(self.device) for t in j] for j in inr])
                    inr_adv = tuple([[t.to(self.device) for t in j] for j in inr_adv])

                    # Convert to WeightSpaceFeatures then to DWS format
                    # DWS expects transposed weights: (batch, in, out, 1) instead of (batch, 1, out, in)
                    clean_wsfeat = WeightSpaceFeatures(*inr)

                    # Apply diffusion defense if enabled (refit mode)
                    if diffusion_refit_mode:
                        # Denoise adversarial image and refit INR
                        x_adv_normalized = x_adv * 2 - 1  # Convert to [-1, 1] for denoiser
                        x_denoised = denoiser(x_adv_normalized)
                        x_denoised = (x_denoised + 1) / 2  # Convert back to [0, 1]
                        # Refit INR from denoised image
                        adv_wsfeat = builder.build_wts_and_bs_from_img(x_denoised)
                    else:
                        adv_wsfeat = WeightSpaceFeatures(*inr_adv)

                    clean_weights_dws, clean_biases_dws = wsfeat_to_dws(clean_wsfeat)
                    adv_weights_dws, adv_biases_dws = wsfeat_to_dws(adv_wsfeat)

                    clean_logits = model((clean_weights_dws, clean_biases_dws))
                    adv_logits = model((adv_weights_dws, adv_biases_dws))

                    clean_pred = clean_logits.argmax(dim=1)
                    adv_pred = adv_logits.argmax(dim=1)
                    clean_correct += (clean_pred == y).sum().item()
                    adv_correct += (adv_pred == y).sum().item()
                    total += y.numel()

        else:
            raise ValueError(f"Evaluation for victim_model={self.victim_model} is not implemented in this pathway.")

        return {
            "clean_acc": clean_correct / max(total, 1),
            "adv_acc": adv_correct / max(total, 1),
            "total": total,
        }

    # ------------------------------
    # INR-space PGD (weight-space features)
    # ------------------------------
    def _run_inr_pgd_attack(
        self,
        eps: float | None,
        steps: int | None,
        gamma: Optional[float] = None,
        logging: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        PGD directly in INR (weight-space) using siren parameters as inputs.
        Supports victim_model: 'nfn', 'nft', and 'scalegmn'.
        """
        class NFTINRWrapper(nn.Module):
            def __init__(self, nfnet: AutoEncoder, clf: nn.Module):
                super().__init__()
                self.nfnet = nfnet # inr -> embedding
                self.clf = clf # embedding -> logit

            def forward(self, wsfeat: WeightSpaceFeatures) -> torch.Tensor:
                emb = self.nfnet.encode(wsfeat) # inr -> embedding
                return self.clf(emb.view(emb.shape[0], 16, 256)) # embedding -> logit

        if logging:
            builder = BatchedINRBuilder(
                batch_size=64,
                sidelen=32 if self.dataset_name == "cifar" else 28,
                hidden_features=32,
                hidden_layers=1,
                c_out=3 if self.dataset_name == "cifar" else 1,
                steps=5000,
                lr=5e-4,
                amp=True,
                device=self.device,
            )
            # plot_dir = os.path.join("experiments", self.attack_name, "inr_adv_plots")
            # os.makedirs(plot_dir, exist_ok=True)

        if self.victim_model not in ("nfn", "nft", "dws", "scalegmn"):
            raise ValueError(
                f"INR-space PGD currently supports victim_model in ['nfn', 'nft', 'dws', 'scalegmn'], got {self.victim_model}."
            )

        # Build loader over siren params + original images/labels
        inr_loader = self._build_original_and_inr_loader()

        # Load victim model(s) using INR-based batch
        victim = self._load_victim_model(self.victim_model, self.dataset_name, inr_loader, **kwargs)
        
        if eps is None:
            eps = 0.3 if self.dataset_name == "mnist" else 0.03
        if steps is None:
            steps = 20
            
        eps = eps * 2 #  siren params are trained with images in [-1, 1] range
        # loss_fn = nn.CrossEntropyLoss()
        if gamma is None:
            print(eps, steps)
            gamma = 2.0 * eps / max(steps, 1)

        if self.victim_model == "nfn":
            model = victim["nfnet"] # inr -> logit

        elif self.victim_model == "nft":
            nfnet: AutoEncoder = victim["nfnet"] # inr -> embedding
            clf: nn.Module = victim["clf"] # embedding -> logit
            model = NFTINRWrapper(nfnet, clf)

        elif self.victim_model == "dws":
            # DWS wrapper to convert WeightSpaceFeatures to DWS format
            class DWSINRWrapper(nn.Module):
                def __init__(self, dws_model):
                    super().__init__()
                    self.dws_model = dws_model

                def forward(self, wsfeat: WeightSpaceFeatures) -> torch.Tensor:
                    # Convert WeightSpaceFeatures to DWS format (transpose + feature dim)
                    # WeightSpaceFeatures: weights shape (batch, 1, out, in)
                    # DWS expects: (batch, in, out, 1) - transposed with feature dim
                    weights, biases = wsfeat_to_dws(wsfeat)
                    return self.dws_model((weights, biases))

            model = DWSINRWrapper(victim["dws"])

        elif self.victim_model == "scalegmn":
            # ScaleGMN wrapper to convert WeightSpaceFeatures to graph format
            # Get direction from config (default to 'forward')
            scalegmn_config = victim.get("config", {})
            scalegmn_args = scalegmn_config.get("scalegmn_args", {})
            scalegmn_direction = scalegmn_args.get("direction", "forward")
            scalegmn_node_pos_embed = scalegmn_args.get("node_pos_embed", False)
            scalegmn_edge_pos_embed = scalegmn_args.get("edge_pos_embed", False)
            model = ScaleGMNINRWrapper(
                scalegmn_model=victim["scalegmn"],
                direction=scalegmn_direction,
                node_pos_embed=scalegmn_node_pos_embed,
                edge_pos_embed=scalegmn_edge_pos_embed,
            )

        else:
            raise ValueError(f"Unsupported victim_model: {self.victim_model}")

        clean_correct = 0
        adv_correct = 0
        total = 0
        proj_mode = kwargs.get("proj_mode", "icop")

        batched_renderer, initial_params = get_batch_siren(self.dataset_name)  # dset_type 매칭
        attack = PGDWSFeat(model=model, 
                            eps=eps, 
                            steps=steps,
                            proj_mode=proj_mode,
                            renderer=batched_renderer,
                            eps_img=eps,
                            )
        
        for i, (params, img, y) in tqdm(enumerate(inr_loader)):
            wsfeat = WeightSpaceFeatures(*params).to(self.device)
            y = y.to(self.device, non_blocking=True)

            adv_wsfeat = attack(wsfeat, y)
            # with torch.enable_grad() if proj_mode == "icop" else torch.no_grad():
            with torch.no_grad():
                clean_logits = model(wsfeat)
                adv_logits = model(adv_wsfeat)

                clean_pred = clean_logits.argmax(dim=1)
                adv_pred = adv_logits.argmax(dim=1)

                clean_correct += (clean_pred == y).sum().item()
                adv_correct += (adv_pred == y).sum().item()
                total += y.numel()


            if logging and i % 10 == 0:
                # transform adv_wsfeat back to image space and save it side by side with clean_img
                adv_img = builder.build_img_from_wts_and_bs(wts_and_bs=adv_wsfeat.to("cpu"), if_wsfeat=True).detach().cpu()
                # clean_img = builder.build_img_from_wts_and_bs(wts_and_bs=wsfeat)
                img = img.permute(0, 2, 3, 1).detach().cpu()
                img = (img + 1.0) / 2.0

                # report, _, _ = assert_within_eps(img, adv_img, eps, norm='linf')
                # print(f"Step {i}: {report}")

                fig, axes = plt.subplots(2, 2, figsize=(10, 10))
                for j in range(2):
                    axes[j, 0].imshow(img[j])
                    axes[j, 0].set_title("Clean image")
                    axes[j, 1].imshow(adv_img[j])
                    axes[j, 1].set_title("Reconstructed from Perturbed INR")
                    axes[j, 0].axis("off"), axes[j, 1].axis("off")
                plt.tight_layout()
                plt.savefig(os.path.join(self.exp_plot_path, f"{i}.png"))
                plt.close(fig)

        return {
            "clean_acc": clean_correct / max(total, 1),
            "adv_acc": adv_correct / max(total, 1),
            "total": total,
            "eps": eps,
            "steps": steps,
            "gamma": gamma,
            "attack_space": "inr",
        }

    # ------------------------------
    # Embedding-space PGD (NFT only)
    # ------------------------------
    def _run_embedding_pgd_attack(
        self,
        eps: float = 0.1,
        steps: int = 7,
        gamma: Optional[float] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        PGD directly on NFN embeddings, evaluated with the NFT classifier.
        Supports victim_model: 'nft' only.
        """
        if self.victim_model != "nft":
            raise ValueError(f"Embedding-space PGD currently supports victim_model='nft' only, got {self.victim_model}")

        # Build loader over siren params, original images, embeddings and labels
        siren_path = self.get_siren_path()
        embedding_path = os.path.join(
            self.base_path,
            "basemodels",
            self.victim_model,
            self.dataset_name,
            "inr2array",
            "embeddings.pt",
        )
        dset = SirenOriginalAndEmbeddingDataset(
            siren_path=siren_path,
            siren_prefix="randinit_smaller",
            data_path=os.path.join(self.base_path, "raw"),
            embedding_path=embedding_path,
            split="test",
            split_points=[45000, 50000] if self.dataset_name == "cifar" else [55000, 60000],
        )
        emb_loader = DataLoader(dset, batch_size=64, shuffle=False, num_workers=8, drop_last=False)

        # Load NFT victim (nfnet encoder + classifier)
        victim = self._load_victim_model("nft", self.dataset_name, emb_loader, **kwargs)
        # nfnet: AutoEncoder = victim["nfnet"]
        clf: nn.Module = victim["clf"]

        class EmbeddingWrapper(nn.Module):
            def __init__(self, clf: nn.Module):
                super().__init__()
                self.clf = clf

            def forward(self, embedding: torch.Tensor) -> torch.Tensor:
                # embeddings are stored as (B, 16, 256) or flattened
                if embedding.dim() == 3:
                    emb = embedding
                else:
                    emb = embedding.view(embedding.shape[0], 16, 256)
                return self.clf(emb)

        model = EmbeddingWrapper(clf).to(self.device)
        loss_fn = nn.CrossEntropyLoss()
        if gamma is None:
            gamma = 2.0 * eps / max(steps, 1)

        clean_correct = 0
        adv_correct = 0
        total = 0

        for i, (_, _, embedding, y) in enumerate(emb_loader):
            embedding = embedding.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            adv_embedding = PGD(
                embedding,
                loss_fn,
                y=y,
                model=model,
                eps=eps,
                steps=steps,
                gamma=gamma,
                norm="linf",
                randinit=True,
                cuda=self.device.type == "cuda",
            )

            with torch.no_grad():
                clean_logits = model(embedding)
                adv_logits = model(adv_embedding)

                clean_pred = clean_logits.argmax(dim=1)
                adv_pred = adv_logits.argmax(dim=1)

                clean_correct += (clean_pred == y).sum().item()
                adv_correct += (adv_pred == y).sum().item()
                total += y.numel()

            # embedding cannot be visualized 

        return {
            "clean_acc": clean_correct / max(total, 1),
            "adv_acc": adv_correct / max(total, 1),
            "total": total,
            "eps": eps,
            "steps": steps,
            "gamma": gamma,
            "attack_space": "embedding",
        }

    # ------------------------------
    # End-to-end (MWT pipeline)
    # ------------------------------
    # def _run_end_to_end(self, **kwargs: Any) -> Dict[str, Any]:
    #     # Delegates to existing entrypoint, which manages its own config and evaluation.
    #     run_e2e_main(**kwargs)
    #     # return {"status": "completed"}

    # ------------------------------
    # Hypernet: train wrapper and attack wrapper
    # ------------------------------
    # def train_hypernet(
    #     self,
    #     **kwargs: Any,
    # ) -> Dict[str, Any]:
    #     """
    #     Thin wrapper to call the hypernet training script via subprocess to avoid import-time argparse issues.
    #     """
    #     surrogate = train_hypernet_main(**kwargs)
    #     return surrogate


    # def run_hypernet_attack(self, surrogate=None, **kwargs: Any) -> Dict[str, Any]:
    #     run_hypernet_main(surrogate=surrogate, **kwargs)
    #     return {"status": "completed"}

    # ------------------------------
    # Surrogate: train wrapper and attack wrapper
    # ------------------------------
    # def run_train_surrogate(
    #     self,
    #     **kwargs: Any,
    # ) -> Dict[str, Any]:
    #     """
    #     Launch surrogate training using available scripts.
    #     - fd: attacks/surrogate/FD_surrogate_attack.py
    #     - naive: attacks/surrogate/naive_surrogate_attack.py
    #     """
    #     if self.attack_type == "i2e-fd":
    #         surrogate = train_surrogate_inr(**kwargs, type="FD")
    #     elif self.attack_type == "i2e-naive":
    #         surrogate = train_surrogate_inr(**kwargs, type="Naive")
    #     else:
    #         raise ValueError(f"Unknown surrogate type: {self.attack_type}")

    #     # return {"status": "training_launched", "type": self.attack_type, "surrogate": surrogate}
    #     return surrogate

    # def run_surrogate_attack(
    #     self,
    #     surrogate: nn.Module,
    #     **kwargs: Any,
    # ) -> Dict[str, Any]:
    #     """
    #     For now, reuse the hypernet attack path since it composes a surrogate + NFN + classifier and runs PGD.
    #     If a distinct surrogate-attack execution is required, plug it similarly here.
    #     """
    #     run_surrogate_attack(surrogate=surrogate, **kwargs)

    # ------------------------------
    # Utils
    # ------------------------------
    @staticmethod
    def _dir_has_files(path: str, prefix: Optional[str] = None) -> bool:
        if not os.path.isdir(path):
            return False
        if prefix is None:
            return len([p for p in os.listdir(path) if os.path.isfile(os.path.join(path, p))]) > 0
        pattern = os.path.join(path, f"{prefix}*.pt")
        return len(glob.glob(pattern)) > 0

    # ------------------------------
    # i2i hyperparameter search
    # ------------------------------
    def run_i2i_hparam_search(self, **kwargs: Any) -> Dict[str, Any]:
        """
        Simple grid search over i2i hypernet hyperparameters.

        Uses downstream hypernet attack adv_acc as the objective (lower is better).
        """
        lr_list = kwargs.get("i2i_lr_list") or [kwargs.get("lr")]
        kl_list = kwargs.get("i2i_kl_list") or [kwargs.get("kl_weight")]
        fw_list = kwargs.get("i2i_fw_list") or [kwargs.get("fw_weight")]

        print(
            f"Running i2i hyperparameter search over "
            f"{len(lr_list)} lr × {len(kl_list)} kl_weight × {len(fw_list)} fw_weight combinations"
        )

        base_ckpt_root = kwargs.get(
            "i2i_search_ckpt_root",
            "/mnt/data0/jayoung/INR-Robustness/attacks/hypernet",
        )
        os.makedirs(base_ckpt_root, exist_ok=True)

        best_cfg: Optional[Dict[str, Any]] = None
        best_result: Optional[Dict[str, Any]] = None
        all_results = []

        for lr in lr_list:
            for kl in kl_list:
                for fw in fw_list:
                    run_name = f"lr{lr}_kl{kl}_fw{fw}"
                    exp_ckpt_path = os.path.join(
                        base_ckpt_root,
                        f"{self.dataset_name}_{lr}_{kl}_{fw}",
                    )
                    os.makedirs(exp_ckpt_path, exist_ok=True)

                    run_kwargs = dict(kwargs)
                    run_kwargs.update(
                        lr=lr,
                        kl_weight=kl,
                        fw_weight=fw,
                        exp_ckpt_path=exp_ckpt_path,
                    )

                    # Initialize wandb run for this hyperparameter combination
                    self.wandb.init_run(
                        name=run_name,
                        group=f"i2i_search_{self.dataset_name}",
                        tags=[self.dataset_name, "i2i", "hyperparam_search"],
                        config=dict(dataset=self.dataset_name, **run_kwargs),
                    )

                    print(f"\n=== [i2i search] Training hypernet: {run_name} ===", flush=True)
                    surrogate = run_train_hypernet(dataset_name=self.dataset_name, wandb_manager=self.wandb, **run_kwargs)

                    print(f"=== [i2i search] Evaluating hypernet attack: {run_name} ===", flush=True)
                    result = run_hypernet_attack(dataset_name=self.dataset_name, surrogate=surrogate, victim_model=self.victim_model, **run_kwargs)

                    adv_acc = float(result.get("adv_acc", 1.0))
                    clean_acc = float(result.get("clean_acc", 0.0))

                    run_summary = {
                        "lr": lr,
                        "kl_weight": kl,
                        "fw_weight": fw,
                        "clean_acc": clean_acc,
                        "adv_acc": adv_acc,
                        "total": int(result.get("total", 0)),
                        "exp_ckpt_path": exp_ckpt_path,
                    }
                    all_results.append(run_summary)

                    self.wandb.log({
                        "i2i_search/lr": lr,
                        "i2i_search/kl_weight": kl,
                        "i2i_search/fw_weight": fw,
                        "i2i_search/clean_acc": clean_acc,
                        "i2i_search/adv_acc": adv_acc,
                        "i2i_search/total": run_summary["total"],
                    })

                    if best_result is None or adv_acc < float(best_result["adv_acc"]):
                        best_result = result
                        best_cfg = {
                            "lr": lr,
                            "kl_weight": kl,
                            "fw_weight": fw,
                            "exp_ckpt_path": exp_ckpt_path,
                        }

                    self.wandb.finish_run()
        print("\n=== [i2i search] Finished ===", flush=True)
        print(f"Best config: {best_cfg}")
        print(f"Best result: {best_result}")

        return {
            "best_cfg": best_cfg,
            "best_result": best_result,
            "all_results": all_results,
        }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, default="attacks/configs/i2e_naive/cifar.yaml", help="config file path")
    parser.add_argument("--dataset_name", type=str, default="mnist")
    parser.add_argument("--attack_type", type=str, help="gaussian | transfer | e2e | i2i | i2e-fd | i2e-naive | i2i-fd | i2i-hypernet")
    parser.add_argument("--attack_space", type=str, default="image", help="attack space: image | inr | embedding (default: image)")
    parser.add_argument("--victim_model", type=str, default="nft", help="nft | nfn | scalegmn")
    parser.add_argument("--logging", type=bool, default=False)
    parser.add_argument("--proj_mode", type=str, default="icop", help="icop | image_linf | weight_linf (default: icop)")
    parser.add_argument("--lr", type=float, default=0.00005, help="learning rate")
    parser.add_argument("--inr_path", type=int, default="sirens/ablation_siren/depth0_width32_scale30/cifar", help="siren path")
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--base_path", type=str, default="/mnt/data0/jayoung/INR-Robustness", help="Base path for saving outputs")

    # i2e-fd and i2i-fd (surrogate-based attacks)
    parser.add_argument("--lam_emb", type=float, default=1.0, help="lambda for embedding loss (i2e)")
    parser.add_argument("--lam_inr", type=float, default=1.0, help="lambda for INR weight loss (i2i)")
    parser.add_argument("--lam_der", type=float, default=0.001, help="lambda for derivative loss")
    parser.add_argument("--lam_cls", type=float, default=0.1, help="lambda for classifier loss")
    parser.add_argument("--alpha", type=float, default=0.001, help="alpha for surrogate attack (FD perturbation)")

    # i2i
    parser.add_argument("--kl_weight", type=float, default=0.1, help="lambda for latent loss")
    parser.add_argument("--fw_weight", type=float, default=100, help="lambda for weight loss")
    parser.add_argument("--i2i_search", action="store_true", help="run i2i hyperparameter search instead of a single run")
    parser.add_argument("--i2i_lr_list", type=float, nargs="+", default=None, help="candidate learning rates for i2i search")
    parser.add_argument("--i2i_kl_list", type=float, nargs="+", default=None, help="candidate kl_weight values for i2i search")
    parser.add_argument("--i2i_fw_list", type=float, nargs="+", default=None, help="candidate fw_weight values for i2i search")
    parser.add_argument("--i2i_search_ckpt_root", type=str, default=None, help="root dir for i2i search checkpoints (optional)")

    args, unknown = parser.parse_known_args()
    config = load_config(args.config)
    print(config.exp_ckpt_path, config.attack_type)
    if config.exp_ckpt_path is None and config.attack_type == "i2e-fd":
        config.exp_ckpt_path = f"{args.base_path}/attacks/surrogate/FD_surrogate_attack/{config.dataset_name}_{args.lr}_{args.lam_emb}_{args.lam_der}_{args.lam_cls}_{args.alpha}"
        print(config.exp_ckpt_path)
    elif config.exp_ckpt_path is None and config.attack_type == "i2e-naive":
        config.exp_ckpt_path = f"{args.base_path}/attacks/surrogate/Naive_surrogate_attack/{config.dataset_name}_{args.lr}_100epochs"
        print(config.exp_ckpt_path)

    elif config.exp_ckpt_path is None and config.attack_type == "i2i-fd":
        config.exp_ckpt_path = (
            f"{args.base_path}/attacks/surrogate/i2i_FD_surrogate_attack/"
            f"{config.dataset_name}_{args.lr}_{args.lam_inr}_{args.lam_der}_{args.lam_cls}_{args.alpha}"
        )
        print(config.exp_ckpt_path)
    elif config.exp_ckpt_path is None and config.attack_type == "i2i-naive":
        config.exp_ckpt_path = (
            f"{args.base_path}/attacks/surrogate/i2i_Naive_surrogate_attack/"
            f"{config.dataset_name}_{args.lr}_{args.lam_inr}_{args.lam_der}_{args.lam_cls}_{args.alpha}"
        )
        print(config.exp_ckpt_path)
    elif config.exp_ckpt_path is None and config.attack_type == "i2i-hypernet":
        config.exp_ckpt_path = (
            f"{args.base_path}/attacks/surrogate/i2i_HyperNet_surrogate_attack/"
            f"{config.dataset_name}_{args.lr}"
        )
        print(config.exp_ckpt_path)

    # Override config with CLI hyperparameters where applicable
    config.lr = args.lr
    config.kl_weight = args.kl_weight
    config.fw_weight = args.fw_weight
    config.lam_inr = args.lam_inr
    config.lam_der = args.lam_der
    config.lam_cls = args.lam_cls
    config.alpha = args.alpha

    # i2i search options (may be None / False)
    config.i2i_search = args.i2i_search
    config.i2i_lr_list = args.i2i_lr_list
    config.i2i_kl_list = args.i2i_kl_list
    config.i2i_fw_list = args.i2i_fw_list
    if args.i2i_search_ckpt_root is not None:
        config.i2i_search_ckpt_root = args.i2i_search_ckpt_root

    print(config)

    # Create WandbManager for standalone execution
    wandb_manager = WandbManager(enabled=args.wandb)
    if args.wandb:
        wandb_manager.init_run(
            name=f"{config.dataset_name}_{config.victim_model}_{config.attack_type}",
            group=f"attack_{config.attack_type}_{config.dataset_name}",
            tags=[config.dataset_name, config.victim_model, f"attack:{config.attack_type}"],
            config=config,
        )

    try:
        mgr = Attacks(
            attack_space=config.attack_space,
            attack_type=config.attack_type,
            dataset_name=config.dataset_name,
            victim_model=config.victim_model,
            base_path=args.base_path,
            wandb_manager=wandb_manager,
        )
        result = mgr.run(**config)
        if result is not None:
            print(result)
            # Log final results
            wandb_manager.log_summary({
                "final/clean_acc": result.get("clean_acc"),
                "final/adv_acc": result.get("adv_acc"),
                "final/total": result.get("total"),
            })
    finally:
        wandb_manager.finish_run()


if __name__ == "__main__":
    main()

