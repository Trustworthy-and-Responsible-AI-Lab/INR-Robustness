import os
import time
import glob
from typing import Any, Dict, Optional, List
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from basemodels.utils.nfn.siren_utils import get_batch_inr
from basemodels.utils.nfn.data_utils import get_SirenAdnOriginalDataset, SirenOriginalAndEmbeddingDataset
from basemodels.model_loading import load_victim_model, load_victim_for_at
from basemodels.model_loading import load_transfer as run_train_transfer_surrogate
from basemodels.training import *

from utils.wandb_manager import WandbManager
from utils.path_config import PathConfig
from utils.config_utils import load_config

from attacks.utils import BatchedINRBuilder, DEFAULT_EPS, DEFAULT_EPS_STD
from attacks.mwt_e2e_attack import main as run_end_to_end_attack
from attacks.hypernet.train_hypernet.train_img_neural_process import main as run_train_hypernet
from attacks.surrogate.train_surrogate import main as run_train_surrogate

from attacks.attack_methods import (
    run_pgd,
    run_pgd_against_surrogate,
    run_image_gaussian_attack,
    run_inr_perturbation_attack,
    run_inr_pgd,
    run_embedding_pgd,
    run_evaluate_classifiers,
)

# Defense imports
from defences import (
    create_defended_model,
    DiffusionDenoiser,
    DiffusionConfig,
    create_diffusion_defense,
    # Adversarial training
    ATConfig,
    EmbeddingSpaceAT,
    INRSpaceAT,
)

DEFAULT_EPS = {"cifar": 0.03, "mnist": 0.3, "fashion": 0.1, "shapenet": 0.03}
SPLIT_POINTS = {"mnist": [55000, 60000], "fashion": [55000, 60000], "cifar": [45000, 50000], "shapenet": None}
class Attacks:

    # Supported configurations
    SUPPORTED_MODELS = ["nft", "nft_fixed", "nft_random", "nfn", "nfn_fixed", "nfn_random", "scalegmn", "scalegmn_aug", "scalegmn_fixed", "mwt", "dws", "dws_aug", "dws_fixed", "inr2vec", "inr2vec_aug", "inr2vec_random", "mlp_fixed", "mlp_aug", "mlp_random", "mlp_random_2"]
    SUPPORTED_ATTACK_TYPES = ["gaussian", "transfer", "e2e", "i2i", "i2i-hypernet", "i2e-fd", "i2e-naive", "i2i-fd", "i2i-naive"]
    SUPPORTED_ATTACK_SPACES = ["image", "inr", "embedding"]
    SUPPORTED_DATASETS = ["mnist", "fashion", "cifar"]
    SUPPORTED_DEFENSES = ["gaussian_noise", "diffusion", "embedding_at", "inr_at", "adversarial", None]

    def __init__(self,
                 attack_space: str,
                 attack_type: str,
                 dataset_name: str,
                 victim_model: str,
                 base_path: str,
                 wandb_manager: Optional[WandbManager] = None,
                 defense_config: Optional[Dict[str, Any]] = None,
        ):

        self.attack_space = attack_space
        self.attack_type = attack_type
        self.dataset_name = dataset_name
        self.victim_model = victim_model
        self.base_path = base_path
        self.path_config = PathConfig(base_path=base_path)

        self.wandb = wandb_manager

        # Defense configuration
        self.defense_config = defense_config
        self.defense_enabled = defense_config is not None and defense_config.get("enabled", False)
        self.defense_type = defense_config.get("type") if defense_config else None
        self.defense_params = defense_config.get("params", {}) if defense_config else {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Generate attack name for logging
        self.attack_name = f"{self.attack_space}_{self.attack_type}_{self.dataset_name}_{self.victim_model}_{time.strftime('%m%d_%H%M%S')}"
        self.exp_plot_path = self.path_config.get_attack_plot_dir(
            attack_type=self.attack_type,
            dataset=self.dataset_name,
            victim_model=self.victim_model,
        )
        self.inr_config = None
        self.custom_siren_path = None
        self.ddp_info = None
    # @property
    # def wandb(self) -> WandbManager:
    #     """Get wandb manager, creating default disabled one if not provided."""
    #     if self._wandb_manager is None:
    #         self._wandb_manager = WandbManager(enabled=False)
    #     return self._wandb_manager

    # def set_wandb_manager(self, manager: WandbManager):
    #     """Set wandb manager (for suite integration)."""
    #     self._wandb_manager = manager

    def get_siren_path(self):
        """Get SIREN path (custom or INR-config-aware default)."""
        if self.custom_siren_path:
            return self.custom_siren_path
        if self.inr_config is not None:
            return self.inr_config.get_inr_path(self.base_path, self.dataset_name)
        return os.path.join(self.base_path, "sirens", f"siren_{self.dataset_name}_wts")

    def ensure_basemodel_trained(self, **kwargs) -> bool:
        """Check if base model checkpoint exists, and train if not.

        This ensures that for INR ablation experiments, the base model is trained
        on the specific INR configuration before running attacks.

        Args:
            **kwargs: Additional arguments passed to train_basemodel()

        Returns:
            True if model was already trained or training succeeded, False otherwise
        """
        ckpt_path = self.path_config.get_basemodel_checkpoint(
            model=self.victim_model,
            dataset=self.dataset_name,
            inr_config=self.inr_config,
            latent_dim=kwargs.get('latent_dim', 256),
        )

        basemodel_path = ckpt_path['basemodel']
        classifier_ckpt_path = ckpt_path.get('classifier', None)
        if os.path.exists(basemodel_path):
            if classifier_ckpt_path is not None:
                if not os.path.exists(classifier_ckpt_path) and not kwargs.get('resume_training', False):
                    print(f"{self.victim_model.upper()} encoder checkpoint found: {ckpt_path}")
                    print(f"But classifier checkpoint missing: {classifier_ckpt_path}")
                    print(f"Training classifier only...")
                    kwargs['train_encoder'] = False
                    kwargs['train_classifier'] = True
                elif kwargs.get('resume_training', False):
                    if not os.path.exists(classifier_ckpt_path):
                        print(f"Resuming training {self.victim_model.upper()} encoder: {ckpt_path}")
                        print(f"Classifier checkpoint missing: {classifier_ckpt_path}")
                        print(f"Training both encoder and classifier...")
                        kwargs['train_encoder'] = True
                        kwargs['train_classifier'] = True
                    else:
                        print(f"Resuming training {self.victim_model.upper()} encoder: {ckpt_path}")
                else: 
                    print(f"Base model checkpoint found: {ckpt_path}")
                    return True
            elif kwargs.get('resume_training', False):
                print(f"Resuming training {self.victim_model.upper()} encoder: {ckpt_path}")
                kwargs['train_encoder'] = True
            else:
                print(f"Base model checkpoint found: {ckpt_path}")
                return True
        else:
            print(f"Base model checkpoint NOT found: {ckpt_path}")
        # print(f"Training {self.victim_model.upper()} for {self.dataset_name}...")

        print(f"INR config: depth={self.inr_config.depth} width={self.inr_config.width} scale={self.inr_config.scale}")

        try:
            result = self.train_basemodel(**kwargs)
            # Check if training succeeded by checking result status and checkpoint existence
            if result.get("status") == "failed":
                print(f"Base model training failed: {result.get('error', 'Unknown error')}")
                return False
            # Double-check checkpoint actually exists after training
            if not os.path.exists(result.get('checkpoint')):
                print(f"Training completed but checkpoint not found at: {result.get('checkpoint')}")
                return False
            print(f"Base model training completed. Checkpoint saved to: {result.get('checkpoint')}")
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
                - type: str ('gaussian_noise', 'diffusion', 'embedding_at', 'inr_at')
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

    def _get_at_type(self, defense_type: str = None) -> Optional[str]:
        """Convert defense_type to at_type for path config.

        Args:
            defense_type: Defense type string, or None to use self.defense_type

        Returns:
            'embedding', 'inr', or None
        """
        dtype = defense_type if defense_type is not None else self.defense_type
        if dtype in ('embedding_at', 'adversarial'):
            return 'embedding'
        elif dtype == 'inr_at':
            return 'inr'
        return None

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

        elif self.defense_type in ("embedding_at", "inr_at"):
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
            ddim_steps=self.defense_params.get("ddim_steps", 10),
            mode=self.defense_params.get("mode", "denoise_only"),
            model_path=self.defense_params.get("model_path"),
        )

        return DiffusionDenoiser(
            dataset=self.dataset_name,
            config=config,
            device=str(self.device),
        )

    def train_adversarial(
        self,
        dataset_name: str,
        base_path: str,
        victim_model: str = "nft",
        at_type: str = "embedding",
        **kwargs
    ) -> Dict[str, str]:
        """
        Train a model with adversarial training defense.

        Args:
            dataset_name: 'mnist', 'fashion', or 'cifar'
            base_path: Base path for data and checkpoints
            victim_model: Base model type ('nft', 'nfn', 'dws', 'scalegmn', 'inr2vec')
            at_type: Adversarial training type:
                - 'embedding': Embedding-space AT (NFT, INR2Vec - models with encoder+classifier)
                - 'inr': INR/weight-space AT with ICOP projection (all models)
            **kwargs: Additional arguments:
                - eps: Perturbation bound (default: dataset-specific)
                - steps: PGD steps (default: 20)
                - alpha: Step size (default: 2*eps/steps)
                - lambda_adv: Adversarial loss weight (default: 0.5)
                - num_epochs: Training epochs (default: 100)
                - batch_size: Batch size (default: 64)
                - lr: Learning rate (default: 1e-4)
                - inr_config: Optional INR config for ablation
                - wandb_manager: Optional WandbManager

        Returns:
            Dict with checkpoint paths
        """
        from torch.optim import AdamW
        from torch.utils.data import DataLoader
        from basemodels.utils.nfn.data_utils import get_SirenAdnOriginalDataset
        from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures

        # Extract config
        inr_config = kwargs.get('inr_config', None)
        wandb_manager = kwargs.get('wandb_manager', None)

        path_config = PathConfig(base_path=base_path)

        # Get siren path
        siren_path = kwargs.get('siren_path', None)
        if siren_path is None and inr_config is not None:
            siren_path = inr_config.get_inr_path(base_path, dataset_name)

        # Setup directories
        defense_dir = path_config.get_basemodel_dir(model=victim_model, dataset=dataset_name, inr_config=inr_config, at_type=at_type)

        os.makedirs(defense_dir, exist_ok=True)

        # Dataset
        data_path = os.path.join(base_path, "raw")
        split_points = {"mnist": [55000, 60000], "fashion": [55000, 60000], "cifar": [45000, 50000]}
        dataset_split_points = split_points.get(dataset_name, [55000, 60000])
        siren_prefix = inr_config.prefix if inr_config else None

        train_dataset = get_SirenAdnOriginalDataset(
            siren_path=siren_path,
            siren_prefix=siren_prefix,
            data_path=data_path,
            split="train",
            split_points=dataset_split_points,
        )

        batch_size = kwargs.get('batch_size', 64)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)

        # AT Config
        at_config = ATConfig(
            eps=kwargs.get('eps', DEFAULT_EPS[dataset_name] if at_type == "inr" else DEFAULT_EPS_STD[dataset_name]),
            steps=kwargs.get('steps', 20),
            alpha=kwargs.get('alpha', None),
            lambda_adv=kwargs.get('lambda_adv', 0.5),
            random_start=kwargs.get('random_start', True),
        )
        if at_config.alpha is None:
            at_config.alpha = 2 * at_config.eps / at_config.steps

        # Load base model and create AT trainer
        device = kwargs.get('device', 'cuda')

        if at_type == "embedding":
            # Embedding-space AT for models with encoder+classifier architecture
            if victim_model not in ("nft", "inr2vec"):
                raise ValueError(f"Embedding AT only supports 'nft' and 'inr2vec', got '{victim_model}'")

            # Load the victim model using helper function
            victim_dict = self._load_victim_model(
                victim_model=victim_model,
                dataset_name=dataset_name,
                base_path=base_path,
                device=device,
                inr_config=inr_config,
                path_config=path_config,
                testloader=train_loader,
                at_type="embedding"
            )

            # Create unified model that takes wsfeat -> logits
            victim_wrapper = VictimWrapper(
                model_type=victim_model,
                model_dict=victim_dict,
                device=device
            )

            # Create AT trainer
            at_trainer = EmbeddingSpaceAT(victim_wrapper, at_config)

            # Optimizer (only classifier for embedding-space AT)
            # optimizer = AdamW(classifier.parameters(), lr=kwargs.get('lr', 1e-4))
            # model_to_save = {'encoder': encoder, 'classifier': classifier}
            optimizer = AdamW(victim_wrapper.parameters(), lr=kwargs.get('lr', 1e-4))
            model_to_save = {'victim_wrapper': victim_wrapper}

        elif at_type == "inr":
            # INR/weight-space AT with ICOP projection for any model type

            # Load the victim model using helper function
            victim_dict = self._load_victim_model(
                victim_model=victim_model,
                dataset_name=dataset_name,
                base_path=base_path,
                device=device,
                inr_config=inr_config,
                path_config=path_config,
                testloader=train_loader,
                at_type="inr"
            )

            # Create unified model that takes wsfeat -> logits
            victim_wrapper = VictimWrapper(
                model_type=victim_model,
                model_dict=victim_dict,
                device=device
            )

            # Create renderer for ICOP projection
            sidelen = 28 if dataset_name in ("mnist", "fashion") else 32
            c_out = 1 if dataset_name in ("mnist", "fashion") else 3
            # hidden_features = inr_config.width if inr_config else 32
            # hidden_layers = inr_config.depth if inr_config else 1
            # first_omega_0 = inr_config.scale if inr_config else 30.0

            # renderer = 
            # 
            # 
            # BatchedINRBuilder(
            #     sidelen=sidelen,
            #     c_out=c_out,
            #     hidden_features=32,
            #     hidden_layers=1,
            #     first_omega_0=30,
            #     hidden_omega_0=30,
            #     device=device,
            # )
            batched_renderer, initial_params = get_batch_inr(self.dataset_name)  # dset_type 매칭
            # import pdb; pdb.set_trace()
            # Create INR-space AT trainer
            # eps_img = kwargs.get('eps_img', at_config.eps)
            at_trainer = INRSpaceAT(
                model=victim_wrapper,
                config=at_config,
                renderer=batched_renderer,
                # eps_img=eps_img,
            )

            # Optimizer for INR-space AT (all trainable parameters)
            optimizer = AdamW(victim_wrapper.parameters(), lr=kwargs.get('lr', 1e-4))
            model_to_save = {'victim_wrapper': victim_wrapper}

        else:
            raise ValueError(f"Unknown AT type: '{at_type}'. Supported: 'embedding', 'inr'")

        # Training loop
        num_epochs = kwargs.get('num_epochs', 100)
        best_adv_acc = 0.0
        total_batches = len(train_loader)

        print(f"Starting adversarial training: {at_type} on {victim_model}")
        print(f"AT Config: eps={at_config.eps}, steps={at_config.steps}, lambda_adv={at_config.lambda_adv}")
        print(f"Training for {num_epochs} epochs, {total_batches} batches per epoch")
        print(f"Defense checkpoint will be saved to: {defense_dir}")
        import sys
        sys.stdout.flush()

        for epoch in range(num_epochs):
            at_trainer.train()
            epoch_metrics = {'total_loss': 0, 'clean_loss': 0, 'adv_loss': 0, 'clean_acc': 0, 'adv_acc': 0}
            num_batches = 0

            print(f"\n[Epoch {epoch+1}/{num_epochs}]")
            sys.stdout.flush()

            for batch_idx, batch in enumerate(train_loader):
                params, img, encoder_B, label = batch
                wsfeat = WeightSpaceFeatures(*params).to(device)
                img = img.to(device)
                encoder_B = encoder_B.to(device)
                label = label.to(device)

                # Both EmbeddingSpaceAT and INRSpaceAT use wsfeat-only train_step
                metrics = at_trainer.train_step(wsfeat, label, optimizer)

                for k, v in metrics.items():
                    epoch_metrics[k] += v
                num_batches += 1

                # Log every 10 batches
                if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
                    avg_loss = epoch_metrics['total_loss'] / num_batches
                    avg_clean_acc = epoch_metrics['clean_acc'] / num_batches
                    avg_adv_acc = epoch_metrics['adv_acc'] / num_batches
                    print(f"  Batch {batch_idx+1}/{total_batches} - Loss: {avg_loss:.4f}, Clean: {avg_clean_acc:.4f}, Adv: {avg_adv_acc:.4f}")
                    sys.stdout.flush()

            # Average metrics
            for k in epoch_metrics:
                epoch_metrics[k] /= num_batches

            if wandb_manager is not None:
                wandb_manager.log({f"at/{k}": v for k, v in epoch_metrics.items()})
            print(f"Epoch {epoch+1}/{num_epochs} Summary - Loss: {epoch_metrics['total_loss']:.4f}, "
                f"Clean Acc: {epoch_metrics['clean_acc']:.4f}, Adv Acc: {epoch_metrics['adv_acc']:.4f}")
            sys.stdout.flush()

            # Save best model
            if epoch_metrics['adv_acc'] > best_adv_acc:
                best_adv_acc = epoch_metrics['adv_acc']
                save_dict = {
                    'config': at_config,
                    'epoch': epoch,
                    'adv_acc': best_adv_acc,
                    'at_type': at_type,
                    'victim_model': victim_model,
                }
                for name, model in model_to_save.items():
                    save_dict[name] = model.state_dict()
                torch.save(save_dict, os.path.join(defense_dir, "best.pt"))

        # Save final model
        save_dict = {
            'config': at_config,
            'epoch': num_epochs - 1,
            'at_type': at_type,
            'victim_model': victim_model,
        }
        for name, model in model_to_save.items():
            save_dict[name] = model.state_dict()
        torch.save(save_dict, os.path.join(defense_dir, "last.pt"))

        print(f"Adversarial training completed. Best adv acc: {best_adv_acc:.4f}")
        return {"checkpoint": os.path.join(defense_dir, "best.pt"), "adv_acc": best_adv_acc}


    def train_diffusion(
        self,
        dataset_name: str,
        base_path: str,
        **kwargs
    ) -> Dict[str, str]:
        """
        Train a diffusion model for denoising defense.

        Args:
            dataset_name: 'mnist', 'fashion', or 'cifar'
            base_path: Base path for data and checkpoints
            **kwargs: Additional arguments:
                - image_size: Image size (default: 28 for mnist/fashion, 32 for cifar)
                - num_channels: UNet channels (default: 128)
                - num_res_blocks: Number of residual blocks (default: 3)
                - diffusion_steps: Diffusion timesteps (default: 1000)
                - noise_schedule: 'linear' or 'cosine' (default: 'cosine')
                - batch_size: Batch size (default: 128)
                - lr: Learning rate (default: 1e-4)
                - num_iterations: Training iterations (default: 500000)
                - save_interval: Checkpoint save interval (default: 10000)
                - wandb_manager: Optional WandbManager

        Returns:
            Dict with checkpoint path
        """
        import sys
        diffusion_path = os.path.join(self.base_path, "defences", "improved-diffusion")
        if diffusion_path not in sys.path:
            sys.path.insert(0, diffusion_path)

        from improved_diffusion import dist_util, logger
        from improved_diffusion.image_datasets import load_data
        from improved_diffusion.resample import create_named_schedule_sampler
        from improved_diffusion.script_util import create_model_and_diffusion
        from improved_diffusion.train_util import TrainLoop

        # Setup output directory
        path_config = PathConfig(base_path=base_path)
        out_dir = os.path.join(base_path, "defences", "diffusion", dataset_name)
        os.makedirs(out_dir, exist_ok=True)

        # Configure logger
        logger.configure(dir=out_dir)

        # Dataset-specific defaults
        if dataset_name == "cifar":
            default_image_size = 32
            default_channels = 3
        else:  # mnist, fashion
            default_image_size = 28
            default_channels = 1

        # Model and diffusion config
        image_size = kwargs.get('image_size', default_image_size)
        num_channels = kwargs.get('num_channels', 128)
        num_res_blocks = kwargs.get('num_res_blocks', 3)
        diffusion_steps = kwargs.get('diffusion_steps', 1000)
        noise_schedule = kwargs.get('noise_schedule', 'cosine')

        model_kwargs = {
            'image_size': image_size,
            'num_channels': num_channels,
            'num_res_blocks': num_res_blocks,
            'num_heads': kwargs.get('num_heads', 4),
            'num_heads_upsample': kwargs.get('num_heads_upsample', -1),
            'attention_resolutions': kwargs.get('attention_resolutions', '16,8'),
            'dropout': kwargs.get('dropout', 0.0),
            'learn_sigma': kwargs.get('learn_sigma', True),
            'sigma_small': kwargs.get('sigma_small', False),
            'class_cond': kwargs.get('class_cond', False),
            'diffusion_steps': diffusion_steps,
            'noise_schedule': noise_schedule,
            'timestep_respacing': kwargs.get('timestep_respacing', ''),
            'use_kl': kwargs.get('use_kl', False),
            'predict_xstart': kwargs.get('predict_xstart', False),
            'rescale_timesteps': kwargs.get('rescale_timesteps', True),
            'rescale_learned_sigmas': kwargs.get('rescale_learned_sigmas', True),
            'use_checkpoint': kwargs.get('use_checkpoint', False),
            'use_scale_shift_norm': kwargs.get('use_scale_shift_norm', True),
            'in_channels': default_channels,
        }

        print(f"Creating diffusion model for {dataset_name}...")
        model, diffusion = create_model_and_diffusion(**model_kwargs)
        model.to(dist_util.dev())

        schedule_sampler = create_named_schedule_sampler(
            kwargs.get('schedule_sampler', 'uniform'), diffusion
        )

        # Data loader
        data_path = os.path.join(base_path, "raw")
        batch_size = kwargs.get('batch_size', 128)

        print(f"Loading data from {data_path}...")
        data = load_data(
            data_name=dataset_name,
            data_dir=data_path,
            batch_size=batch_size,
            image_size=image_size,
            class_cond=model_kwargs['class_cond'],
        )

        # Training
        print(f"Starting diffusion training...")
        print(f"  Image size: {image_size}")
        print(f"  Channels: {default_channels}")
        print(f"  Diffusion steps: {diffusion_steps}")
        print(f"  Noise schedule: {noise_schedule}")

        TrainLoop(
            model=model,
            diffusion=diffusion,
            data=data,
            batch_size=batch_size,
            microbatch=kwargs.get('microbatch', -1),
            lr=kwargs.get('lr', 1e-4),
            ema_rate=kwargs.get('ema_rate', '0.9999'),
            log_interval=kwargs.get('log_interval', 100),
            save_interval=kwargs.get('save_interval', 10000),
            resume_checkpoint=kwargs.get('resume_checkpoint', ''),
            use_fp16=kwargs.get('use_fp16', False),
            fp16_scale_growth=kwargs.get('fp16_scale_growth', 1e-3),
            schedule_sampler=schedule_sampler,
            weight_decay=kwargs.get('weight_decay', 0.0),
            lr_anneal_steps=kwargs.get('lr_anneal_steps', 0),
        ).run_loop()

        # Find the latest checkpoint
        checkpoints = glob.glob(os.path.join(out_dir, "model*.pt"))
        if checkpoints:
            latest_ckpt = max(checkpoints, key=os.path.getctime)
            print(f"Diffusion training completed. Checkpoint: {latest_ckpt}")
            return {"checkpoint": latest_ckpt}
        else:
            print("Warning: No checkpoint found after training")
            return {"checkpoint": None}

    def _load_surrogate_for_defense(self, testloader: DataLoader) -> tuple:
        """
        Load surrogate model for diffusion defense with surrogate mode.

        Returns:
            Tuple of (surrogate, weight_shapes, bias_shapes) or (None, None, None) if not available
        """
        from src.attacks.surrogate.train_surrogate import I2IMLP, get_inr_param_count_from_shapes
        from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures

        side = 32 if self.dataset_name == "cifar" else 28
        c_out = 3 if self.dataset_name == "cifar" else 1

        # Get weight/bias shapes from first batch
        first_batch = next(iter(testloader))
        # first_batch[1] is the INR weights tuple: (weights_tuple, biases_tuple)
        sample_wsfeat = WeightSpaceFeatures(*first_batch[1]).to("cpu")
        weight_shapes = [tuple(w.shape[1:]) for w in sample_wsfeat.weights]
        bias_shapes = [tuple(b.shape[1:]) for b in sample_wsfeat.biases]

        total_params = get_inr_param_count_from_shapes(weight_shapes, bias_shapes)

        # Create surrogate model
        surrogate = I2IMLP(
            in_features=c_out * side * side,
            out_features=total_params,
            hidden_features=512,
            hidden_layers=3,
        ).to(self.device)

        # Try to load pre-trained surrogate
        surrogate_dir = self.path_config.get_attack_checkpoint_dir(
            attack_type="i2i-naive",
            dataset=self.dataset_name,
            victim_model=self.victim_model,
            inr_params=self.inr_config,
        )
        surrogate_ckpt = os.path.join(surrogate_dir, "best_surrogate.pt")
        if os.path.exists(surrogate_ckpt):
            print(f"Loading surrogate for defense from {surrogate_ckpt}")
            surrogate.load_state_dict(torch.load(surrogate_ckpt, weights_only=False, map_location=self.device))
            surrogate.eval()
            return surrogate, weight_shapes, bias_shapes
        else:
            print(f"Warning: Surrogate not found at {surrogate_ckpt}")
            print("Cannot use surrogate defense mode without trained surrogate.")
            print("Falling back to denoise_only mode (using pre-computed INR weights).")
            return None, None, None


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
        # if not isinstance(result, dict):
        #     result = {"raw_result": result}

        # Standardize keys
        # standardized = {
        #     "cls_acc": result.get("cls_acc", 0.0),
        #     "surrogate_clean_acc": result.get("surrogate_clean_acc", 0.0),
        #     "surrogate_adv_acc": result.get("surrogate_adv_acc", 0.0),
        #     "clean_acc": result.get("clean_acc", 0.0),
        #     "adv_acc": result.get("adv_acc", 0.0),
        #     "total": result.get("total", result.get("total_samples", 0)),
        #     "eps": result.get("eps", None),
        #     "steps": result.get("steps", None),
        #     "gamma": result.get("gamma", None),
        #     "status": result.get("status", "success"),
        #     # Defense information
        #     "defense_enabled": self.defense_enabled,
        #     "defense_type": self.defense_type,
        #     "defense_params": self.defense_params if self.defense_enabled else None,
        # }
        standardized = result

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
        
        model_type = model_type or self.victim_model
        # gpu_ids = gpu_ids or self.gpu_ids

        # if model_type not in self.SUPPORTED_MODELS:
        #     raise ValueError(f"Unsupported model_type: {model_type}. Choose from {self.SUPPORTED_MODELS}")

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
            "inr2vec": train_inr2vec,
            "mlp": train_mlp,
        }

        try:
            result = training_func_map[model_type.split("_")[0]](
                dataset_name=self.dataset_name,
                base_path=self.base_path,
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

    def train_defense(
        self,
        defense_type: str = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Train a defense mechanism.

        Args:
            defense_type: Type of defense to train:
                - 'adversarial' or 'embedding_at': Embedding-space adversarial training (NFT, INR2Vec)
                - 'inr_at': INR/weight-space adversarial training with ICOP (all models)
                - 'diffusion': Train diffusion model for denoising defense
            **kwargs: Additional training arguments passed to defense trainers.
                For adversarial training:
                    - eps: Perturbation bound (default: 0.1)
                    - steps: PGD steps (default: 10)
                    - lambda_adv: Adversarial loss weight (default: 0.5)
                    - num_epochs: Training epochs (default: 100)
                    - lr: Learning rate (default: 1e-4)
                For diffusion training:
                    - diffusion_steps: Number of diffusion timesteps (default: 1000)
                    - noise_schedule: 'linear' or 'cosine' (default: 'cosine')
                    - num_iterations: Training iterations (default: 500000)

        Returns:
            Dict containing checkpoint paths and training info.

        Example:
            mgr = Attacks(dataset_name="mnist", victim_model="nft")
            # Train embedding-space adversarial defense
            result = mgr.train_defense(defense_type="adversarial", eps=0.1, num_epochs=50)
            # Train diffusion denoising defense
            result = mgr.train_defense(defense_type="diffusion", diffusion_steps=1000)
        """
        if defense_type is None:
            raise ValueError(
                "defense_type must be specified. "
                f"Supported types: 'adversarial', 'embedding_at', 'inr_at', 'diffusion'"
            )

        print(f"\n{'='*60}")
        print(f"Training defense: {defense_type.upper()}")
        print(f"Dataset: {self.dataset_name.upper()}, Base model: {self.victim_model.upper()}")
        print(f"{'='*60}\n")

        kwargs['inr_config'] = self.inr_config
        kwargs['siren_path'] = self.inr_config.get_inr_path(self.base_path, self.dataset_name)
        kwargs['prefix'] = self.inr_config.prefix

        # Pass wandb manager if available
        if hasattr(self, 'wandb_manager') and self.wandb_manager is not None:
            kwargs['wandb_manager'] = self.wandb_manager

        try:
            if defense_type in ('adversarial', 'embedding_at'):
                result = self.train_adversarial(
                    dataset_name=self.dataset_name,
                    base_path=self.base_path,
                    victim_model=self.victim_model,
                    at_type='embedding',
                    attack_type=self.attack_type,
                    **kwargs
                )
            elif defense_type == 'inr_at':
                result = self.train_adversarial(
                    dataset_name=self.dataset_name,
                    base_path=self.base_path,
                    victim_model=self.victim_model,
                    at_type='inr',
                    attack_type=self.attack_type,
                    **kwargs
                )
            elif defense_type == 'diffusion':
                result = train_diffusion(
                    dataset_name=self.dataset_name,
                    base_path=self.base_path,
                    **kwargs
                )
            else:
                raise ValueError(
                    f"Unknown defense_type: {defense_type}. "
                    f"Supported: 'adversarial', 'embedding_at', 'inr_at', 'diffusion'"
                )

            print(f"\n{'='*60}")
            print(f"Defense training completed: {defense_type.upper()}")
            if isinstance(result, dict):
                for key, value in result.items():
                    print(f"  {key}: {value}")
            print(f"{'='*60}\n")

            return {"defense_type": defense_type, "result": result, "status": "success"}

        except Exception as e:
            print(f"Defense training failed for {defense_type}: {e}")
            import traceback
            traceback.print_exc()
            return {"defense_type": defense_type, "error": str(e), "status": "failed"}

    def evaluate_with_defense(
        self,
        defense_type: str,
        defense_checkpoint: str = None,
        attack_type: str = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Evaluate a defended model against adversarial attacks.

        Args:
            defense_type: Type of defense ('adversarial', 'embedding_at', 'inr_at',
                         'diffusion', 'gaussian_noise')
            defense_checkpoint: Path to defense checkpoint (for AT defenses).
                               If None, uses default path based on defense_type.
            attack_type: Attack type to evaluate against. If None, uses self.attack_type.
            **kwargs: Additional arguments:
                For evaluation:
                    - eps: Attack epsilon (default: 0.3 for mnist, 0.03 for cifar)
                    - steps: Attack steps (default: 20)
                    - batch_size: Evaluation batch size (default: 64)
                For diffusion defense:
                    - timestep: Diffusion timestep (default: 100)
                For gaussian noise defense:
                    - sigma: Noise standard deviation (default: 0.25)

        Returns:
            Dict containing evaluation metrics (clean_acc, adv_acc, etc.)

        Example:
            mgr = Attacks(dataset_name="mnist", victim_model="nft")
            # Evaluate adversarially trained model
            result = mgr.evaluate_with_defense(
                defense_type="adversarial",
                defense_checkpoint="path/to/at_checkpoint.pt",
                attack_type="gaussian",
                eps=0.3
            )
        """
        from torch.utils.data import DataLoader
        from basemodels.utils.nfn.data_utils import get_SirenAdnOriginalDataset
        from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures

        attack_type = attack_type or self.attack_type

        print(f"\n{'='*60}")
        print(f"Evaluating defense: {defense_type.upper()}")
        print(f"Dataset: {self.dataset_name.upper()}, Attack: {attack_type.upper()}")
        print(f"{'='*60}\n")

        # Setup test dataset
        siren_path = self.get_siren_path()
        data_path = os.path.join(self.base_path, "raw")
        split_points = {"mnist": [55000, 60000], "fashion": [55000, 60000], "cifar": [45000, 50000]}
        dataset_split_points = split_points.get(self.dataset_name, [55000, 60000])
        siren_prefix = self.inr_config.prefix if self.inr_config else None

        test_dataset = get_SirenAdnOriginalDataset(
            siren_path=siren_path,
            siren_prefix=siren_prefix,
            data_path=data_path,
            split="test",
            split_points=dataset_split_points,
        )

        batch_size = kwargs.get('batch_size', 64)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

        # Load defended model based on defense type
        if defense_type in ('adversarial', 'embedding_at', 'inr_at'):
            # Load adversarially trained model
            if defense_checkpoint is None:
                at_type = 'embedding' if defense_type in ('adversarial', 'embedding_at') else 'inr'
                defense_checkpoint = os.path.join(
                    self.path_config.get_basemodel_dir(
                        model=self.victim_model, dataset=self.dataset_name, inr_config=self.inr_config, at_type=at_type
                    ),
                    "best.pt"
                )

            if not os.path.exists(defense_checkpoint):
                raise FileNotFoundError(f"Defense checkpoint not found: {defense_checkpoint}")

            ckpt = torch.load(defense_checkpoint, weights_only=False)

            # Reconstruct the model based on saved info
            if ckpt.get('at_type') == 'embedding' or defense_type in ('adversarial', 'embedding_at'):
                # Load NFT components
                victim_dict = load_victim_model(   
                    victim_model=self.victim_model,
                    dataset_name=self.dataset_name,
                    base_path=self.base_path,
                    device=self.device,
                    inr_config=self.inr_config,
                    path_config=self.path_config,
                    train_loader=test_loader,
                    at_type="embedding"
                )

                # Load saved weights
                if 'encoder' in ckpt and ckpt['encoder'] is not None:
                    victim_dict['nfnet'].load_state_dict(ckpt['encoder'])
                if 'classifier' in ckpt and ckpt['classifier'] is not None:
                    victim_dict['clf'].load_state_dict(ckpt['classifier'])

                victim_wrapper = VictimWrapper(
                    model_type=self.victim_model,
                    model_dict=victim_dict,
                    device=self.device
                )
            else:
                # INR-space AT - load victim wrapper
                victim_dict = load_victim_model(
                    victim_model=self.victim_model,
                    dataset_name=self.dataset_name,
                    base_path=self.base_path,
                    device=self.device,
                    inr_config=self.inr_config,
                    path_config=self.path_config,
                    train_loader=test_loader,
                    at_type="embedding"
                )

                victim_wrapper = VictimWrapper(
                    model_type=self.victim_model,
                    model_dict=victim_dict,
                    device=self.device
                )

                if 'victim_wrapper' in ckpt:
                    victim_wrapper.load_state_dict(ckpt['victim_wrapper'])

            defended_model = victim_wrapper.eval()

        elif defense_type == 'gaussian_noise':
            # Gaussian noise defense
            sigma = kwargs.get('sigma', 0.25)

            # Load base victim model
            victim_dict = load_victim_for_at(
                victim_model=self.victim_model,
                dataset_name=self.dataset_name,
                base_path=self.base_path,
                device=self.device,
                inr_config=self.inr_config,
                path_config=self.path_config,
                train_loader=test_loader,
            )

            victim_wrapper = VictimWrapper(
                model_type=self.victim_model,
                model_dict=victim_dict,
                device=self.device
            ).eval()

            defended_model = create_defended_model(
                model=victim_wrapper,
                model_type=self.victim_model,
                sigma=sigma,
            )

        elif defense_type == 'diffusion':
            # Diffusion denoising defense
            timestep = kwargs.get('timestep', 100)

            # Load base victim model
            victim_dict = load_victim_for_at(
                victim_model=self.victim_model,
                dataset_name=self.dataset_name,
                base_path=self.base_path,
                device=self.device,
                inr_config=self.inr_config,
                path_config=self.path_config,
                train_loader=test_loader,
            )

            victim_wrapper = VictimWrapper(
                model_type=self.victim_model,
                model_dict=victim_dict,
                device=self.device
            ).eval()

            diffusion_config = DiffusionConfig(
                timestep=timestep,
                model_path=defense_checkpoint,
            )

            defended_model = create_diffusion_defense(
                dataset=self.dataset_name,
                config=diffusion_config,
                classifier=victim_wrapper,
                mode='denoise_only',
            )

        else:
            raise ValueError(f"Unknown defense_type: {defense_type}")

        # Evaluate against attacks
        eps = kwargs.get('eps', DEFAULT_EPS[self.dataset_name])
        steps = kwargs.get('steps', 20)

        clean_correct, adv_correct, total = 0, 0, 0

        for batch in tqdm(test_loader, desc=f"Evaluating {defense_type}"):
            params, img, label = batch
            wsfeat = WeightSpaceFeatures(*params).to(self.device)
            label = label.to(self.device)

            # Clean evaluation
            with torch.no_grad():
                if defense_type == 'diffusion':
                    # Diffusion defense works on images
                    img = img.to(self.device)
                    clean_logits = defended_model(img, wsfeat)
                else:
                    clean_logits = defended_model(wsfeat)

            clean_pred = clean_logits.argmax(dim=1)
            clean_correct += (clean_pred == label).sum().item()

            # For now, we evaluate clean accuracy only
            # Full adversarial evaluation would require attack generation
            total += label.numel()

        clean_acc = clean_correct / max(total, 1)

        print(f"\n{'='*60}")
        print(f"Defense Evaluation Results")
        print(f"  Defense: {defense_type}")
        print(f"  Clean Accuracy: {clean_acc:.4f}")
        print(f"{'='*60}\n")

        return {
            "defense_type": defense_type,
            "clean_acc": clean_acc,
            "total": total,
            "status": "success"
        }

    def _apply_at_defense_to_dict(
        self,
        victim_dict: Dict[str, Any],
        dataset_name: str,
        victim_model: str,
    ) -> Dict[str, Any]:
        """Apply adversarial training defense weights to victim model dict.

        This is used for gaussian/transfer attacks that work with model dicts
        instead of VictimWrapper.

        Args:
            victim_dict: Dictionary containing model components
            dataset_name: Dataset name
            victim_model: Victim model type

        Returns:
            Updated victim_dict with AT defense weights if enabled
        """
        if not self.defense_enabled:
            return victim_dict

        if self.defense_type not in ("embedding_at", "inr_at", "adversarial"):
            return victim_dict

        # Determine AT checkpoint path
        at_type = 'embedding' if self.defense_type in ('adversarial', 'embedding_at') else 'inr'
        defense_checkpoint = self.defense_params.get("checkpoint")

        if defense_checkpoint is None:
            defense_checkpoint = os.path.join(
                self.path_config.get_basemodel_dir(
                    model=victim_model, dataset=dataset_name, inr_config=self.inr_config, at_type=at_type
                ),
                "best.pt"
            )

        if not os.path.exists(defense_checkpoint):
            print(f"Warning: AT defense checkpoint not found: {defense_checkpoint}")
            print("Running with base model (no AT defense applied)")
            return victim_dict

        print(f"Loading adversarial training defense from: {defense_checkpoint}")
        ckpt = torch.load(defense_checkpoint, weights_only=False, map_location=self.device)

        # The checkpoint contains 'victim_wrapper' state dict with keys like 'nfnet.xxx', 'clf.xxx', etc.
        # We need to extract each model's state by filtering by prefix
        if 'victim_wrapper' in ckpt:
            wrapper_state = ckpt['victim_wrapper']
            for key, model in victim_dict.items():
                if model is not None and hasattr(model, 'load_state_dict'):
                    prefix = f"{key}."
                    model_state = {k[len(prefix):]: v for k, v in wrapper_state.items() if k.startswith(prefix)}
                    if model_state:
                        model.load_state_dict(model_state)
                        print(f"  Loaded AT weights -> {key}")
            print(f"AT defense loaded successfully (type={at_type})")
        else:
            # Legacy format: try old keys for backward compatibility
            if at_type == 'embedding':
                if 'encoder' in ckpt and ckpt['encoder'] is not None:
                    if 'nfnet' in victim_dict and victim_dict['nfnet'] is not None:
                        victim_dict['nfnet'].load_state_dict(ckpt['encoder'])
                        print("  Loaded AT encoder weights -> nfnet")
                    elif 'encoder' in victim_dict and victim_dict['encoder'] is not None:
                        victim_dict['encoder'].load_state_dict(ckpt['encoder'])
                        print("  Loaded AT encoder weights -> encoder")
                if 'classifier' in ckpt and ckpt['classifier'] is not None:
                    if 'clf' in victim_dict and victim_dict['clf'] is not None:
                        victim_dict['clf'].load_state_dict(ckpt['classifier'])
                        print("  Loaded AT classifier weights -> clf")
            print(f"AT defense loaded (legacy format, type={at_type})")

        return victim_dict

    SURROGATE_TRAIN_FUNC = {
        "i2i-hypernet": run_train_hypernet,
        "i2i-fd": run_train_surrogate,
        "i2i-naive": run_train_surrogate,
        "i2e-fd": run_train_surrogate,
        "i2e-naive": run_train_surrogate,
        "transfer": run_train_transfer_surrogate,
    }
    DATALOADER_MAP = {
        "inr": get_SirenAdnOriginalDataset,
        "embedding": SirenOriginalAndEmbeddingDataset,
    }
    # ------------------------------
    # Public API
    # ------------------------------
    def run(
        self,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        kwargs["path_config"] = self.path_config
        kwargs["inr_config"] = self.inr_config
        kwargs["exp_plot_path"] = self.exp_plot_path
        kwargs["victim_model"] = self.victim_model
        kwargs["attack_type"] = self.attack_type
        kwargs["attack_space"] = self.attack_space
        kwargs["wandb_manager"] = self.wandb
        kwargs["ddp_info"] = self.ddp_info
            
        if not self.ensure_basemodel_trained(**kwargs):
            raise RuntimeError(
                f"Base model training failed for {self.victim_model} on {self.dataset_name}. "
                f"Cannot proceed with attack."
            )

        if "exp_ckpt_path" not in kwargs or kwargs["exp_ckpt_path"] is None:
            kwargs["exp_ckpt_path"] = self.path_config.get_attack_checkpoint_path(
                attack_type=self.attack_type,
                dataset=self.dataset_name,
                inr_params=self.inr_config,
                attack_params=kwargs,
            )

        if self.attack_type.startswith("i2e") and "embedding_path" not in kwargs:
            kwargs["embedding_path"] = self.path_config.get_embedding_path(
                model=self.victim_model,
                dataset=self.dataset_name,
                inr_config=self.inr_config,
                latent_dim=kwargs.get("latent_dim", 256),
            )

        # load victim model and wrap with AT defense if enabled
        victim_wrapped = load_victim_model(
                                        dataset_name=self.dataset_name,
                                        device=self.device, 
                                        load_state=True, 
                                        return_wrapped=True,
                                        **kwargs)
                                        
        # Apply AT defense if enabled
        # victim_wrapped = load_at_defended_victim_model(victim_wrapper=victim_wrapped) #TODO
        victim_wrapped.eval()

        kwargs["victim_wrapped"] = victim_wrapped

        # Build INR helper
        sidelen = 32 if self.dataset_name == "cifar" else 28
        c_out = 3 if self.dataset_name == "cifar" else 1
        builder = BatchedINRBuilder(
            sidelen=sidelen,
            hidden_features=self.inr_config.width,
            hidden_layers=self.inr_config.depth,
            first_omega_0=self.inr_config.scale,
            hidden_omega_0=self.inr_config.scale,
            c_out=c_out,
        )

        kwargs["builder"] = builder

        # Build dataloaders
        dataloader_kwargs = {"siren_path": self.inr_config.get_inr_path(base_path=self.base_path, dataset=self.dataset_name),
                             "siren_prefix": self.inr_config.prefix,
                             "data_path": self.path_config.data_path, 
                             "split_points": SPLIT_POINTS[self.dataset_name]}
        
        def _build_dataloader(loader_type="inr", split=["train", "val", "test"]):
            if kwargs.get("embedding_path", None) and loader_type == "embedding":
                dataloader_kwargs["embedding_path"] = kwargs["embedding_path"]
            datasets = {s: self.DATALOADER_MAP[loader_type](**dataloader_kwargs, split=s) for s in split}
            return tuple(DataLoader(dset, batch_size=kwargs.get("batch_size", 128), shuffle=s=='train', num_workers=2, drop_last=False) for s, dset in datasets.items())

        result = {}
        if kwargs.get("evaluate_classifier", False):
            print("Evaluating classifier accuracy on clean test set")
            kwargs["dataloader"] = (None, None, _build_dataloader(loader_type="inr", split=["test"])[0])
            res = run_evaluate_classifiers(**kwargs)
            print(f"Classifier accuracy on {self.dataset_name}: {res['cls_acc']:.4f}")
            result = result | res
        
        if self.attack_space == "image":
            assert self.attack_type in ("gaussian", "transfer", "e2e", "i2i-hypernet", "i2i-fd", "i2i-naive", "i2e-fd", "i2e-naive", "inr2vec", "mlp")
            if self.attack_type == "gaussian":
                kwargs['dataloader'] = _build_dataloader(loader_type="inr", split=["test"])
                return run_image_gaussian_attack(self, **kwargs)
            
            if self.attack_type == "e2e":
                assert self.victim_model == "mwt", "e2e attack only supports MWT victim model"
                return run_end_to_end_attack(base_path=self.base_path, **kwargs)

            kwargs['dataloader'] = _build_dataloader(loader_type="embedding" if "i2e" in self.attack_type else "inr")
            kwargs['surrogate'] = self.SURROGATE_TRAIN_FUNC[self.attack_type](
                dataset_name=self.dataset_name,
                wandb_manager=self.wandb,
                type="FD" if "fd" in self.attack_type else "Naive",
                **kwargs,
            )
            if kwargs.get('attack_against_surrogate', False):
                res = run_pgd_against_surrogate(
                    dataset_name=self.dataset_name,
                    **kwargs)
                result = result | res

            res = run_pgd(
                dataset_name=self.dataset_name,
                **kwargs)
            result = result | res
        
                            
            self.wandb.log({
                "clean_acc": result["clean_acc"],
                "adv_acc": result["adv_acc"],
                "total": result["total"],
            })
            return result

        elif self.attack_space == "inr":
            if self.attack_type in ('gaussian', 'transfer'):
                return run_inr_perturbation_attack(self, **kwargs)
            elif self.attack_type in ("i2i-hypernet", "i2i-fd", "i2i-naive", "i2e-fd", "i2e-naive"):
                print(kwargs)
                return run_inr_pgd(self, **kwargs)
            else:
                raise ValueError(f"Unsupported attack_type for inr space: {self.attack_type}")

        # Embedding-space PGD attack on NFN embeddings (NFT pipeline only).
        elif self.attack_space == "embedding":
            if self.attack_type in ("i2e-fd", "i2e-naive") and self.victim_model in ("nft", "inr2vec"):
                kwargs['dataloader'] = _build_dataloader(loader_type="embedding")
                return run_embedding_pgd(
                    dataset_name=self.dataset_name,
                    **kwargs)

            else:
                raise ValueError(f"Unsupported attack_type for embedding space: {self.attack_type}")

        else:
            raise ValueError(f"Unsupported attack_space: {self.attack_space}")


    # ------------------------------
    # Loader utilities (used by standalone attack functions via ctx)
    # ------------------------------
    def _build_original_and_inr_loader(
        self,
        batch_size: int = 256,
    ) -> DataLoader:
        siren_prefix = self.inr_config.prefix if self.inr_config else None
        dset = get_SirenAdnOriginalDataset(siren_path=self.get_siren_path(),
                                       siren_prefix=siren_prefix,
                                       data_path=os.path.join(self.base_path, "raw"),
                                       split="test",
                                       split_points=[45000, 50000] if self.dataset_name == "cifar" else [55000, 60000],
                                       )
        return DataLoader(dset, batch_size=batch_size, shuffle=False, num_workers=8, drop_last=False)

    def _build_perturbed_loader(
        self,
        dataset_name: str,
        x_adv_path: str,
        inr_adv_dir: str,
        embedding_path: Optional[str] = None,
        inr_adv_prefix: Optional[str] = None,
    ) -> DataLoader:
        # Use custom siren path if set, otherwise use INR-config-aware path
        if self.custom_siren_path and dataset_name == self.dataset_name:
            siren_path = self.custom_siren_path
        elif self.inr_config is not None:
            siren_path = self.inr_config.get_inr_path(self.base_path, dataset_name)
        else:
            siren_path = os.path.join(self.base_path, "sirens", f"siren_{dataset_name}_wts")
        print(f"Using SIREN path: {siren_path}")
        if inr_adv_prefix is None:
            inr_adv_prefix = "inr_adv"
        siren_prefix = self.inr_config.prefix if self.inr_config else None

        dset = PerturbedDataset(
            siren_path=siren_path,
            siren_prefix=siren_prefix,
            data_path=os.path.join(self.base_path, "raw"),
            embedding_path=embedding_path,
            split="test",  # Adversarial samples are generated only for test set
            split_points=[45000, 50000] if dataset_name == "cifar" else [55000, 60000],
            x_adv_path=x_adv_path,
            inr_adv_path=inr_adv_dir,
            inr_adv_prefix=inr_adv_prefix,
        )
        return DataLoader(dset, batch_size=256, shuffle=False, num_workers=8, drop_last=False)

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
    parser.add_argument("--base_path", type=str, default="/nfs/stak/users/hongsa/INR-Robustness", help="Base path for saving outputs")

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

