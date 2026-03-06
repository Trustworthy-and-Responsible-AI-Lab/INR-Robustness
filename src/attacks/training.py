"""Training functions for base model classifiers (NFN, NFT, ScaleGMN, MWT, DWS)."""

import os
import sys
import glob
import time
from typing import List, Dict

import torch

from utils.path_config import PathConfig
from utils.config_utils import load_config
from utils.wandb_manager import WandbManager

SPLIT_POINTS = {"cifar": [45000, 50000], "mnist": [55000, 60000], "fashion": [55000, 60000]}  # Train/Val split at 55k for MNIST and FashionMNIST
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
    path_config = kwargs.get('path_config', None)
    extra_aug = 20 if dataset_name == 'cifar' else 10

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
    cfg.split_points = SPLIT_POINTS[dataset_name]

    # Override dset paths
    if 'dset' not in cfg:
        cfg['dset'] = {}
    cfg['dset']['siren_path'] = inr_config.get_inr_path(base_path, dataset_name)
    cfg['dset']['siren_prefix'] = inr_config.prefix
    cfg['dset']['split_points'] = SPLIT_POINTS[dataset_name]
    cfg['dset']['inr_type'] = inr_config.inr_type


    # Override other kwargs if provided
    if 'batch_size' in kwargs:
        cfg.batch_size = kwargs['batch_size']
    if 'max_steps' in kwargs:
        cfg.max_steps = kwargs['max_steps']
    if 'lr' in kwargs:
        cfg.opt.lr = kwargs['lr']
    if 'seed' in kwargs:
        cfg.seed = kwargs['seed']
    cfg.extra_aug = extra_aug

    cfg.hidden_features = inr_config.width
    cfg.hidden_layers = inr_config.depth
    cfg.first_omega_0 = inr_config.scale
    cfg.hidden_omega_0 = inr_config.scale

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
    path_config = kwargs.get('path_config', None)
    siren_path = inr_config.get_inr_path(base_path, dataset_name)

    latent_dim = kwargs.get('latent_dim', 256)
    extra_aug = 20 if dataset_name == 'cifar' else 10

    base_model_dir = path_config.get_basemodel_dir(model="nft", 
                                                   dataset=dataset_name, 
                                                   inr_config=inr_config, 
                                                   latent_dim=latent_dim
                                                   )
    encoder_dir = os.path.join(base_model_dir, "encoder")
    classifier_dir = os.path.join(base_model_dir, "classifier")
    embedding_dir = os.path.join(base_model_dir, "embeddings")
    os.makedirs(encoder_dir, exist_ok=True)
    os.makedirs(classifier_dir, exist_ok=True)
    os.makedirs(embedding_dir, exist_ok=True)

    results = {}

    # Stage 1: Train AutoEncoder (inr2array)
    # Load dataset-specific config
    config_path = os.path.join(SRC_DIR, "basemodels", "configs", f"inr2array_{dataset_name}.yaml")
    cfg = load_config(config_path)

    # Override with INR-config-aware paths
    cfg.dataset_name = dataset_name
    cfg.data_root_dir = base_path
    cfg.inr2array_model_dir = encoder_dir
    cfg.embedding_dir = embedding_dir

    # Override dset paths
    if 'dset' not in cfg:
        cfg['dset'] = {}
    cfg['dset']['siren_path'] = siren_path
    cfg['dset']['siren_prefix'] = inr_config.prefix
    cfg['dset']['data_path'] = path_config.data_path
    cfg['dset']['split_points'] = SPLIT_POINTS[dataset_name]

    # Override other kwargs
    if 'batch_size' in kwargs:
        cfg.bs = kwargs['batch_size']
    if 'total_steps' in kwargs:
        cfg.total_steps = kwargs['total_steps']
    if 'lr' in kwargs:
        cfg.lr = kwargs['lr']
    if 'latent_dim' in kwargs:
        cfg['pool_cls']['latent_dim'] = latent_dim
    cfg.extra_aug = extra_aug

    if train_encoder:
        # Create wandb manager
        wandb_manager = WandbManager(enabled=kwargs.get('use_wandb', False))

        # Run training
        train_inr2array(cfg, wandb_manager=wandb_manager)
        results["encoder"] = os.path.join(encoder_dir, "best.pt")

    # Stage 2: Train Classifier
    if train_classifier:
        # Create wandb manager
        wandb_manager = WandbManager(enabled=kwargs.get('use_wandb', False))

        # Load classifier config
        config_path = os.path.join(SRC_DIR, "basemodels", "configs", "nft.yaml")
        clf_cfg = load_config(config_path)
        clf_cfg['inr2array'] = cfg
        clf_cfg['latent_clf_dir'] = classifier_dir
        clf_cfg['inr2array_model_dir'] = encoder_dir

        # Override with paths
        clf_cfg.dataset_name = dataset_name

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
    path_config = kwargs.get('path_config', None)
    siren_path = inr_config.get_inr_path(base_path, dataset_name)
    prefix = inr_config.prefix
    extra_aug = 0

    # Determine save directory (INR-config-aware)
    save_dir = path_config.get_basemodel_dir(model="scalegmn", dataset=dataset_name, inr_config=inr_config)
    os.makedirs(save_dir, exist_ok=True)

    # Load dataset-specific config from basemodels/configs/
    config_path = os.path.join(SRC_DIR, "basemodels", "configs", f"scalegmn_{dataset_name}.yaml")
    conf = load_config(config_path)

    conf['prefix'] = prefix
    # Override with INR-config-aware paths
    conf['save_dir'] = save_dir
    conf['data']['dataset_path'] = siren_path
    conf['data']['extra_aug'] = extra_aug

    # Update layer_layout if inr_config is provided
    if inr_config is not None:
        # layer_layout is [input_dim, hidden_widths..., output_dim]
        # For SIREN: [2, width, width, ..., 1] with depth hidden layers
        layer_layout = [2] + [inr_config.width] * (inr_config.depth + 1) + [1 if dataset_name != 'cifar' else 3]
        conf['data']['layer_layout'] = layer_layout

    # Override other kwargs
    if 'num_epochs' in kwargs:
        conf['train_args']['num_epochs'] = kwargs['num_epochs']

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
    conf['dataset_name'] = dataset_name
    conf['epochs'] = epochs
    conf['batch_size'] = batch_size
    conf['save_dir'] = save_dir
    conf['base_path'] = base_path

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


def _ensure_dws_splits_json(siren_path: str, dataset_name: str, prefix: str = "randinit_smaller"):
    """
    Ensure splits.json exists for DWS training. Generate if not present.

    Args:
        siren_path: Path to SIREN/FFN weights directory
        dataset_name: 'mnist', 'fashion', or 'cifar'
        extra_augs: Number of extra augmentations
        prefix: INR prefix ('randinit_smaller' for SIREN, 'ffn' for FFN)
    """
    import json
    import re

    # if extra_augs > 0:
    #     splits_file = os.path.join(siren_path, f"splits_extra_aug_{extra_augs}.json")
    # else:
    splits_file = os.path.join(siren_path, f"{prefix}_splits.json")

    if os.path.exists(splits_file):
        return  # Already exists

    print(f"Generating {prefix}_splits.json for {siren_path}...")

    # Find all SIREN/FFN weight files
    idx_pattern = r"net(\d+)\.pth"
    label_pattern = r"/(\d)s/"
    idx_to_path, idx_to_label = {}, {}


    for sp in glob.glob(f"{siren_path}/{prefix}/[0-9]s/*.pth"):
        idx = int(re.search(idx_pattern, sp).group(1))
        idx_to_path[idx] = sp
        label = int(re.search(label_pattern, sp).group(1))
        idx_to_label[idx] = label

    # Split points aligned with torchvision train/test boundary:
    #   CIFAR:          50k train | 10k test  → val = last 5k of torchvision train, test = torchvision test
    #   MNIST/Fashion:  60k train | 10k test  → val = last 5k of torchvision train, test = torchvision test
    val_point = 45000 if dataset_name == "cifar" else 55000
    test_point = 50000 if dataset_name == "cifar" else 60000

    idx = {
        "train": list(range(val_point)),
        "val": list(range(val_point, test_point)),
        "test": list(range(test_point, len(idx_to_path))),
    }

    # if extra_augs > 0:
    #     current_max_idx = max(idx_to_path.keys()) # 69999 for mnist and fashion, 59999 for cifar
    #     for aug_idx in range(extra_augs):
    #         for sp in glob.glob(f"{siren_path}/{prefix}_aug{aug_idx}_[0-9]s/*.pth"):
    #             curr_idx = int(re.search(idx_pattern, sp).group(1)) + current_max_idx * (aug_idx+1)
    #             idx_to_path[curr_idx] = sp
    #             label = int(re.search(label_pattern, sp).group(1))
    #             idx_to_label[curr_idx] = label
    #     idx['train'].extend(list(range(current_max_idx, current_max_idx + val_point * extra_augs)))

    data_split={"train": {"path": [], "label": []}, "val": {"path": [], "label": []}, "test": {"path": [], "label": []}}
    data_split['train']['path'] = [idx_to_path[i] for i in idx['train']]
    data_split['val']['path'] = [idx_to_path[i] for i in idx['val']]
    data_split['test']['path'] = [idx_to_path[i] for i in idx['test']]

    data_split['train']['label'] = [idx_to_label[i] for i in idx['train']]
    data_split['val']['label'] = [idx_to_label[i] for i in idx['val']]
    data_split['test']['label'] = [idx_to_label[i] for i in idx['test']]

    # Save splits.json
    with open(splits_file, "w") as f:
        json.dump(data_split, f, indent=2)

    print(f"Generated {prefix}_splits.json with {len(data_split['train']['path'])} train, "
          f"{len(data_split['val']['path'])} val, {len(data_split['test']['path'])} test samples")


def _ensure_dws_statistics(siren_path: str, prefix: str = "random_init"):
    """
    Ensure statistics.pth exists for DWS training. Generate if not present.

    Args:
        siren_path: Path to SIREN weights directory (must have splits.json)
        prefix: INR prefix ('randinit_smaller' for SIREN, 'ffn' for FFN)
    """
    import json

    # if extra_augs > 0:
    #     statistics_file = os.path.join(siren_path, f"statistics_extra_aug_{extra_augs}.pth")
    # else:
    statistics_file = os.path.join(siren_path, f"{prefix}_statistics.pth")

    if os.path.exists(statistics_file):
        return  # Already exists

    splits_file = os.path.join(siren_path, f"{prefix}_splits.json")
    if not os.path.exists(splits_file):
        raise FileNotFoundError(f"{prefix}_splits.json not found at {siren_path}. Run _ensure_dws_splits_json first.")

    print(f"Generating statistics for {siren_path}...")

    # Load splits.json
    with open(splits_file, "r") as f:
        data_split = json.load(f)

    # Get train paths
    train_paths = data_split.get("train", {}).get("path", [])
    if not train_paths:
        raise ValueError(f"No training samples found in {splits_file}")

    # Limit number of samples for efficiency
    sample_paths = train_paths

    # Collect weights and biases from all samples
    from basemodels.utils.dws.experiments.data import Batch, INRDataset
    train_set = INRDataset(path=splits_file, split="train", normalize=False)
    train_loader = torch.utils.data.DataLoader(
        dataset=train_set, batch_size=10000, shuffle=True, num_workers=4
    )

    batch: Batch = next(iter(train_loader))
    weights_mean = [w.mean(0) for w in batch.weights]
    weights_std = [w.std(0) for w in batch.weights]
    biases_mean = [w.mean(0) for w in batch.biases]
    biases_std = [w.std(0) for w in batch.biases]

    statistics = {
        "weights": {"mean": weights_mean, "std": weights_std},
        "biases": {"mean": biases_mean, "std": biases_std},
    }

    # Save statistics.pth
    torch.save(statistics, statistics_file)
    print(f"Generated {prefix}_statistics.pth with {len(sample_paths)} samples, {len(weights_mean)} layers")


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
    siren_path = inr_config.get_inr_path(base_path, dataset_name)
    path_config = kwargs.get('path_config', None)

    if siren_path is not None:
        _ensure_dws_splits_json(siren_path, dataset_name, prefix=inr_config.prefix)
        _ensure_dws_statistics(siren_path, prefix=inr_config.prefix)

    # Get INR-config-aware save directory
    save_dir = path_config.get_basemodel_dir(model="dws", dataset=dataset_name, inr_config=inr_config)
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
    conf['prefix'] = inr_config.prefix
    # conf['extra_aug'] = kwargs.get('extra_aug', 0)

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


def train_inr2vec(dataset_name: str, base_path: str,
                  train_encoder: bool = True, train_classifier: bool = True, **kwargs) -> Dict[str, str]:
    """
    Train INR2Vec - 2-stage pipeline for 2D image INRs.
    Stage 1: Train Encoder-Decoder (inr2vec)
    Stage 2: Train Classifier on embeddings

    Args:
        dataset_name: 'mnist', 'fashion', or 'cifar'
        base_path: Base path for data and checkpoints
        train_encoder: Whether to train encoder-decoder
        train_classifier: Whether to train classifier
        inr_config: Optional INRConfig for ablation studies
        siren_path: Optional custom siren path
        use_wandb: Whether to use wandb logging
        wandb_manager: Optional WandbManager for logging

    Returns:
        Dict with paths to best checkpoints
    """
    from basemodels.inr2vec.image_classification.train_inr2vec import Inr2vecTrainer
    from basemodels.inr2vec.image_classification.export_embeddings import export_embeddings
    from basemodels.inr2vec.image_classification.train_classifier import ImageEmbeddingClassifier

    # Extract INR config from kwargs
    inr_config = kwargs.get('inr_config', None)
    siren_path = kwargs.get('siren_path', None)
    wandb_manager = kwargs.get('wandb_manager', None)

    # Use PathConfig for INR-config-aware paths
    path_config = PathConfig(base_path=base_path)

    # Determine siren path
    if siren_path is None:
        siren_path = path_config.get_siren_dir(dataset=dataset_name, inr_config=inr_config)

    # Determine save directories (INR-config-aware)
    base_model_dir = path_config.get_basemodel_dir(
        model="inr2vec", dataset=dataset_name, inr_config=inr_config
    )
    encoder_dir = os.path.join(base_model_dir, "encoder")
    classifier_dir = os.path.join(base_model_dir, "classifier")
    embeddings_dir = os.path.join(base_model_dir, "embeddings")
    os.makedirs(encoder_dir, exist_ok=True)
    os.makedirs(classifier_dir, exist_ok=True)
    os.makedirs(embeddings_dir, exist_ok=True)

    results = {}

    # Get INR architecture params
    if inr_config is not None:
        mlp_hidden_dim = inr_config.width
    else:
        mlp_hidden_dim = 32

    # Stage 1: Train Encoder-Decoder
    if train_encoder:
        # Prepare config for inr2vec trainer
        encoder_config = {
            "dataset_name": dataset_name,
            "siren_path": siren_path,
            "siren_prefix": "shared_init",
            "split_points": SPLIT_POINTS.get(dataset_name),
            "data_path": os.path.join(base_path, "raw"),
            "mlp_hidden_dim": mlp_hidden_dim,
            "num_points_fitting": kwargs.get("num_points_fitting", None),  # None = use all pixels
            "train_bs": kwargs.get("batch_size", 64),
            "val_bs": kwargs.get("batch_size", 64),
            "encoder": {
                "hidden_dims": kwargs.get("encoder_hidden_dims", [128, 256, 512]),
                "embedding_dim": kwargs.get("latent_dim", 256),
            },
            "decoder": {
                "hidden_dim": kwargs.get("decoder_hidden_dim", 256),
                "num_hidden_layers_before_skip": kwargs.get("decoder_layers_before", 3),
                "num_hidden_layers_after_skip": kwargs.get("decoder_layers_after", 3),
            },
            "lr": kwargs.get("lr", 1e-4),
            "wd": kwargs.get("wd", 1e-5),
            "num_epochs": kwargs.get("num_epochs", 100),
            "log_interval": kwargs.get("log_interval", 50),
            "out_dir": encoder_dir,
        }

        # Create and run trainer with wandb support
        trainer = Inr2vecTrainer(encoder_config, wandb_manager=wandb_manager)
        trainer.train()

        results["encoder"] = os.path.join(encoder_dir, "best.pt")

        # Export embeddings after encoder training
        export_config = {
            "ckpt_path": results["encoder"],
            "siren_path": siren_path,
            "siren_prefix": "shared_init",
            "data_path": os.path.join(base_path, "raw"),
            "mlp_hidden_dim": mlp_hidden_dim,
            "batch_size": kwargs.get("batch_size", 64),
            "out_path": os.path.join(embeddings_dir, "embeddings.pt"),
            "save_h5": False,
        }
        export_embeddings(export_config)
        results["embeddings"] = export_config["out_path"]

    # Stage 2: Train Classifier
    if train_classifier:
        embeddings_path = results.get("embeddings", os.path.join(embeddings_dir, "embeddings.pt"))

        # If embeddings don't exist, try to export them from existing encoder
        if not os.path.exists(embeddings_path):
            encoder_ckpt_path = os.path.join(encoder_dir, "best.pt")
            if os.path.exists(encoder_ckpt_path):
                print(f"Embeddings not found at {embeddings_path}. Exporting from encoder checkpoint...")
                export_config = {
                    "ckpt_path": encoder_ckpt_path,
                    "siren_path": siren_path,
                    "siren_prefix": "shared_init",
                    "data_path": os.path.join(base_path, "raw"),
                    "mlp_hidden_dim": mlp_hidden_dim,
                    "batch_size": kwargs.get("batch_size", 64),
                    "out_path": embeddings_path,
                    "save_h5": False,
                }
                export_embeddings(export_config)
                results["embeddings"] = embeddings_path
                print(f"Embeddings exported to {embeddings_path}")
            else:
                raise FileNotFoundError(
                    f"Embeddings not found at {embeddings_path} and encoder checkpoint not found at {encoder_ckpt_path}. "
                    "Run with train_encoder=True first."
                )

        classifier_config = {
            "embeddings_path": embeddings_path,
            "layers_dim": kwargs.get("classifier_layers", [256, 256, 128]),
            "num_classes": 10,
            "train_bs": kwargs.get("classifier_batch_size", 128),
            "val_bs": kwargs.get("classifier_batch_size", 128),
            "lr": kwargs.get("classifier_lr", 1e-3),
            "wd": kwargs.get("classifier_wd", 1e-4),
            "num_epochs": kwargs.get("classifier_epochs", 100),
            "use_interpolation": kwargs.get("use_interpolation", True),
            "out_dir": classifier_dir,
        }

        # Create and run classifier trainer with wandb support
        clf_trainer = ImageEmbeddingClassifier(classifier_config, wandb_manager=wandb_manager)
        clf_trainer.train()

        results["classifier"] = os.path.join(classifier_dir, "best.pt")

    return results

def train_mlp(dataset_name: str, base_path: str, **kwargs) -> str:
    from basemodels.mlp import main as train_mlp_main
    # Load config from basemodels/configs/mlp.yaml
    config_path = os.path.join(SRC_DIR, "basemodels", "configs", "mlp.yaml")
    cfg = load_config(config_path)

    # Extract INR config from kwargs
    inr_config = kwargs.get('inr_config', None)
    path_config = kwargs.get('path_config', None)

    # Determine save directory (INR-config-aware)
    save_dir = path_config.get_basemodel_dir(model="mlp", dataset=dataset_name, inr_config=inr_config)
    os.makedirs(save_dir, exist_ok=True)
    cfg.save_dir = save_dir

    cfg['dset'] = {}
    cfg['dset']['siren_path'] = inr_config.get_inr_path(base_path, dataset_name)
    cfg['dset']['siren_prefix'] = inr_config.prefix
    cfg['dset']['split_points'] = SPLIT_POINTS[dataset_name]

    # Override other kwargs if provided
    if 'batch_size' in kwargs:
        cfg.batch_size = kwargs['batch_size']
    if 'epochs' in kwargs:
        cfg.epochs = kwargs['epochs']
    if 'lr' in kwargs:
        cfg.lr = kwargs['lr']

    # Create wandb manager
    wandb_manager = WandbManager(enabled=kwargs.get('use_wandb', False))

    # Run training
    train_mlp_main(cfg, wandb_manager)

    return os.path.join(save_dir, "best.pt")
