"""
Diffusion Model Denoising Defense for INR-based Classifiers

This module implements defense mechanisms that use diffusion models to
purify adversarial perturbations before classification.

Modes:
- denoise_only: Denoise image in image space (use pre-computed INR weights)
- refit: Denoise image, then refit INR from denoised image (slow but most robust)
- surrogate: Denoise image, then use surrogate to predict INR weights (fast alternative to refit)

References:
- Nie et al., "Diffusion Models for Adversarial Purification" (2022)
"""

import torch
import torch.nn as nn
from typing import Optional, Callable
from dataclasses import dataclass
import time
import logging

# Setup logging for denoising defense
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('[%(name)s] %(message)s'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class DiffusionConfig:
    """Configuration for diffusion denoising defense."""
    timestep: int = 100           # Diffusion timestep for denoising
    multistep: bool = False       # Use multi-step reverse (slower, potentially better)
    ddim_steps: int = 10          # Number of DDIM steps (only used if multistep=True)
    mode: str = 'denoise_only'    # 'denoise_only', 'refit', or 'surrogate'
    model_path: Optional[str] = None  # Path to diffusion model checkpoint


# Dataset-specific default configurations
DATASET_CONFIGS = {
    'cifar': {
        'image_size': 32,
        'channels': 3,
        'model_name': 'cifar10_uncond_50M_500K.pt',
        'normalize_range': (-1, 1),
    },
    'mnist': {
        'image_size': 28,
        'channels': 1,
        'model_name': 'mnist_diffusion.pt',
        'normalize_range': (-1, 1),
    },
    'fashion': {
        'image_size': 28,
        'channels': 1,
        'model_name': 'fashion_diffusion.pt',
        'normalize_range': (-1, 1),
    },
}


class DiffusionDenoiser(nn.Module):
    """
    Diffusion-based denoising defense.

    Uses a pre-trained diffusion model to denoise adversarial inputs
    by adding noise at timestep t and then denoising.
    """

    def __init__(
        self,
        dataset: str,
        config: Optional[DiffusionConfig] = None,
        device: str = 'cuda',
    ):
        """
        Args:
            dataset: Dataset name ('cifar', 'mnist', 'fashion')
            config: Diffusion configuration
            device: Device to run on
        """
        super().__init__()
        self.dataset = dataset.lower()
        self.config = config or DiffusionConfig()
        self.device = device

        # Get dataset-specific config
        if self.dataset not in DATASET_CONFIGS:
            raise ValueError(f"Unknown dataset: {self.dataset}. Supported: {list(DATASET_CONFIGS.keys())}")
        self.dataset_config = DATASET_CONFIGS[self.dataset]

        # Placeholder for diffusion model - will be loaded lazily
        self._diffusion_model = None
        self._diffusion = None

    def _load_diffusion_model(self):
        """Load the diffusion model (lazy loading)."""
        if self._diffusion_model is not None:
            return

        # Dataset-specific model configurations for improved_diffusion
        DIFFUSION_ARGS = {
            'cifar': {
                "image_size": 32,
                "num_channels": 128,
                "num_res_blocks": 3,
                "attention_resolutions": "16,8",
                "dropout": 0.3,
                "learn_sigma": True,
                "diffusion_steps": 4000,
                "noise_schedule": "cosine",
                "in_channels": 3,
            },
            'fashion': {
                "image_size": 28,
                "num_channels": 128,
                "num_res_blocks": 2,
                "attention_resolutions": "14,7",
                "dropout": 0.2,
                "learn_sigma": True,
                "diffusion_steps": 1000,
                "noise_schedule": "cosine",
                "in_channels": 1,
            },
            'mnist': {
                "image_size": 28,
                "num_channels": 128,
                "num_res_blocks": 2,
                "attention_resolutions": "14,7",
                "dropout": 0.2,
                "learn_sigma": True,
                "diffusion_steps": 1000,
                "noise_schedule": "cosine",
                "in_channels": 1,
            }
        }

        try:
            # Add improved_diffusion to path (it's in defences/improved-diffusion/)
            import sys
            import os
            diffusion_path = os.path.join(os.path.dirname(__file__), "improved-diffusion")
            if diffusion_path not in sys.path:
                sys.path.insert(0, diffusion_path)

            from improved_diffusion.script_util import (
                model_and_diffusion_defaults,
                create_model_and_diffusion,
            )

            # Merge defaults with dataset-specific args
            model_kwargs = model_and_diffusion_defaults()
            model_kwargs.update(DIFFUSION_ARGS[self.dataset])

            model, diffusion = create_model_and_diffusion(**model_kwargs)

            # Find checkpoint path
            ckpt_path = self.config.model_path
            if ckpt_path is None:
                # Try to find checkpoint in standard locations
                base_dir = os.path.dirname(__file__)
                project_root = os.path.dirname(os.path.dirname(base_dir))

                # Standard checkpoint locations to try
                candidate_paths = []
                if self.dataset == 'cifar':
                    candidate_paths = [
                        os.path.join(project_root, "defence", "cifar", "cifar10_uncond_vlb_50M_500K.pt"),
                        os.path.join(base_dir, "checkpoints", "cifar", "cifar10_uncond_vlb_50M_500K.pt"),
                    ]
                elif self.dataset == 'mnist':
                    candidate_paths = [
                        os.path.join(project_root, "defence", "mnist", "mnist_diffusion.pt"),
                        os.path.join(base_dir, "checkpoints", "mnist", "mnist_diffusion.pt"),
                    ]
                elif self.dataset == 'fashion':
                    candidate_paths = [
                        os.path.join(project_root, "defence", "fashion", "model220000.pt"),
                        os.path.join(base_dir, "checkpoints", "fashion", "model220000.pt"),
                    ]

                # Find first existing checkpoint
                for path in candidate_paths:
                    if os.path.exists(path):
                        ckpt_path = path
                        break

            # Load checkpoint if found
            if ckpt_path is not None and os.path.exists(ckpt_path):
                print(f"Loading diffusion model from: {ckpt_path}")
                model.load_state_dict(torch.load(ckpt_path, weights_only=False))
            else:
                print(f"Warning: Diffusion model checkpoint not found for {self.dataset}")
                if 'candidate_paths' in dir():
                    print(f"Searched paths: {candidate_paths}")
                print("Please set config.model_path to the checkpoint location")

            model.eval().to(self.device)
            self._diffusion_model = model
            self._diffusion = diffusion

        except ImportError as e:
            raise ImportError(
                f"Failed to import improved_diffusion: {e}. "
                "Make sure improved_diffusion is in the defences/improved-diffusion directory."
            )

    def denoise(self, x: torch.Tensor) -> torch.Tensor:
        """
        Denoise input images using diffusion model.

        Args:
            x: Input images, shape (B, C, H, W), range [-1, 1]

        Returns:
            Denoised images, same shape and range
        """
        start_time = time.time()
        logger.info(f"[Denoise] Starting denoising for batch of {x.shape[0]} images, shape={x.shape}")

        load_start = time.time()
        self._load_diffusion_model()
        load_time = time.time() - load_start
        if load_time > 0.01:  # Only log if loading took noticeable time
            logger.info(f"[Denoise] Model loading took {load_time:.3f}s")

        if self._diffusion_model is None:
            print("Warning: No diffusion model loaded, returning input unchanged")
            return x

        t = self.config.timestep
        logger.info(f"[Denoise] Using timestep t={t}, multistep={self.config.multistep}")

        denoise_start = time.time()
        result = self._denoise(x, t)
        denoise_time = time.time() - denoise_start

        total_time = time.time() - start_time
        logger.info(f"[Denoise] Denoising complete: {denoise_time:.3f}s (total: {total_time:.3f}s, {total_time/x.shape[0]:.3f}s/image)")

        return result

    def _denoise(self, x: torch.Tensor, t: int) -> torch.Tensor:
        """Denoise using improved_diffusion model."""
        batch_size = x.shape[0]
        t_batch = torch.tensor([t] * batch_size, device=self.device)

        # Add noise (forward diffusion)
        forward_start = time.time()
        noise = torch.randn_like(x)
        x_t = self._diffusion.q_sample(x_start=x, t=t_batch, noise=noise)
        forward_time = time.time() - forward_start
        logger.debug(f"[Denoise._denoise] Forward diffusion (q_sample): {forward_time:.4f}s")

        # Denoise (reverse diffusion)
        reverse_start = time.time()
        with torch.no_grad():
            if self.config.multistep:
                # Multi-step reverse with DDIM-style subsampling for speed
                ddim_steps = self.config.ddim_steps
                step_size = max(1, t // ddim_steps)
                timesteps = list(range(t - 1, -1, -step_size))
                if timesteps[-1] != 0:
                    timesteps.append(0)

                logger.info(f"[Denoise._denoise] Multistep reverse: {len(timesteps)} steps (ddim_steps={ddim_steps})")
                out = x_t
                for step_idx, i in enumerate(timesteps):
                    step_start = time.time()
                    t_batch_i = torch.tensor([i] * batch_size, device=self.device)
                    out = self._diffusion.p_sample(
                        self._diffusion_model,
                        out,
                        t_batch_i,
                        clip_denoised=True
                    )['sample']
                    if step_idx % max(1, len(timesteps) // 5) == 0:  # Log every ~20% progress
                        logger.debug(f"[Denoise._denoise] Step {step_idx+1}/{len(timesteps)} (t={i}): {time.time() - step_start:.4f}s")
                reverse_time = time.time() - reverse_start
                logger.info(f"[Denoise._denoise] Multistep reverse complete: {reverse_time:.3f}s")
                return out
            else:
                # Single-step prediction of x_start (fastest)
                out = self._diffusion.p_sample(
                    self._diffusion_model,
                    x_t,
                    t_batch,
                    clip_denoised=True
                )['pred_xstart']
                reverse_time = time.time() - reverse_start
                logger.info(f"[Denoise._denoise] Single-step reverse (p_sample): {reverse_time:.3f}s")
                return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass - denoise the input."""
        return self.denoise(x)


class DiffusionDefendedClassifier(nn.Module):
    """
    Classifier with diffusion denoising defense.

    Denoises input images before passing to INR fitting and classification.
    """

    def __init__(
        self,
        denoiser: DiffusionDenoiser,
        inr_builder: Optional[Callable] = None,
        classifier: nn.Module = None,
        mode: str = 'denoise_only',
        surrogate: Optional[nn.Module] = None,
        surrogate_unflatten: Optional[Callable] = None,
    ):
        """
        Args:
            denoiser: DiffusionDenoiser instance
            inr_builder: Function to fit INR from image (for 'refit' mode)
            classifier: Base classifier (wsfeat -> logits)
            mode: 'denoise_only', 'refit', or 'surrogate'
            surrogate: Surrogate model for 'surrogate' mode (image -> INR weights)
            surrogate_unflatten: Function to unflatten surrogate output to wsfeat
        """
        super().__init__()
        self.denoiser = denoiser
        self.inr_builder = inr_builder
        self.classifier = classifier
        self.mode = mode
        self.surrogate = surrogate
        self.surrogate_unflatten = surrogate_unflatten

        if mode == 'refit' and inr_builder is None:
            raise ValueError("'refit' mode requires inr_builder function")
        if mode == 'surrogate' and (surrogate is None or surrogate_unflatten is None):
            raise ValueError("'surrogate' mode requires surrogate model and unflatten function")

    def forward(
        self,
        images: torch.Tensor,
        wsfeat=None,
        return_denoised: bool = False,
    ):
        """
        Forward pass with denoising.

        Args:
            images: Input images (B, C, H, W)
            wsfeat: Pre-computed INR weights (ignored in 'refit' and 'surrogate' modes)
            return_denoised: If True, also return denoised images

        Returns:
            Logits, and optionally denoised images
        """
        # Denoise images
        denoised = self.denoiser(images)

        if self.mode == 'refit':
            # Fit new INR from denoised image
            new_wsfeat = self.inr_builder(denoised)
            logits = self.classifier(new_wsfeat)
        elif self.mode == 'surrogate':
            # Use surrogate to predict INR weights from denoised image
            batch_size = images.shape[0]
            flat_imgs = denoised.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)
            pred_flat = self.surrogate(flat_imgs)
            new_wsfeat = self.surrogate_unflatten(pred_flat)
            logits = self.classifier(new_wsfeat)
        else:
            # Use existing weights with denoised image
            if wsfeat is not None:
                logits = self.classifier(wsfeat)
            else:
                raise ValueError("'denoise_only' mode requires pre-computed wsfeat")

        if return_denoised:
            return logits, denoised
        return logits


class DiffusionRobustModelMultiDataset(nn.Module):
    """
    Extension of DRM.py to support multiple datasets.

    This class combines diffusion denoising with a classifier,
    supporting MNIST, Fashion-MNIST, and CIFAR-10.
    """

    def __init__(
        self,
        dataset: str,
        classifier: Optional[nn.Module] = None,
        config: Optional[DiffusionConfig] = None,
        classifier_type: str = 'vit',
    ):
        """
        Args:
            dataset: Dataset name
            classifier: Custom classifier (if None, uses default)
            config: Diffusion configuration
            classifier_type: Type of classifier to use
        """
        super().__init__()
        self.dataset = dataset.lower()
        self.config = config or DiffusionConfig()

        # Initialize denoiser
        self.denoiser = DiffusionDenoiser(dataset, config)

        # Initialize classifier
        if classifier is not None:
            self.classifier = classifier
        elif classifier_type == 'vit':
            self.classifier = self._load_vit_classifier()
        else:
            raise ValueError(f"Unknown classifier_type: {classifier_type}")

    def _load_vit_classifier(self) -> nn.Module:
        """Load a ViT classifier for the dataset."""
        try:
            from transformers import AutoModelForImageClassification

            if self.dataset == 'cifar':
                model_name = "aaraki/vit-base-patch16-224-in21k-finetuned-cifar10"
            elif self.dataset == 'mnist':
                model_name = "farleyknight/mnist-digit-classification-2022-09-04"
            elif self.dataset == 'fashion':
                model_name = "abhishek/autotrain_fashion_mnist_vit_base"
            else:
                raise ValueError(f"No default ViT model for dataset: {self.dataset}")

            classifier = AutoModelForImageClassification.from_pretrained(model_name)
            return classifier.eval()

        except ImportError:
            raise ImportError(
                "transformers library required for ViT classifiers. "
                "Install with: pip install transformers"
            )

    def forward(self, x: torch.Tensor, t: Optional[int] = None) -> torch.Tensor:
        """
        Forward pass with denoising and classification.

        Args:
            x: Input images, range [0, 1]
            t: Diffusion timestep (overrides config if provided)

        Returns:
            Classification logits
        """
        # Convert to [-1, 1] range for diffusion
        x_normalized = x * 2 - 1

        # Override timestep if provided
        if t is not None:
            original_t = self.denoiser.config.timestep
            self.denoiser.config.timestep = t

        # Denoise
        denoised = self.denoiser(x_normalized)

        # Restore timestep
        if t is not None:
            self.denoiser.config.timestep = original_t

        # Resize for ViT if needed
        if hasattr(self.classifier, 'config') and hasattr(self.classifier.config, 'image_size'):
            target_size = self.classifier.config.image_size
            if isinstance(target_size, int):
                target_size = (target_size, target_size)
            denoised = torch.nn.functional.interpolate(
                denoised, target_size, mode='bicubic', antialias=True
            )

        # Convert back to [0, 1] for classifier
        denoised_01 = (denoised + 1) / 2

        # Classify
        with torch.no_grad():
            out = self.classifier(denoised_01)

        # Handle different output formats
        if hasattr(out, 'logits'):
            return out.logits
        return out


def create_diffusion_defense(
    dataset: str,
    config: Optional[DiffusionConfig] = None,
    classifier: Optional[nn.Module] = None,
    inr_builder: Optional[Callable] = None,
    mode: str = 'denoise_only',
) -> nn.Module:
    """
    Factory function to create diffusion defense.

    Args:
        dataset: Dataset name
        config: Diffusion configuration
        classifier: Base classifier
        inr_builder: INR fitting function (for 'refit' mode)
        mode: Defense mode

    Returns:
        Defended classifier
    """
    config = config or DiffusionConfig(mode=mode)
    denoiser = DiffusionDenoiser(dataset, config)

    if classifier is None:
        # Return standalone diffusion model
        return DiffusionRobustModelMultiDataset(dataset, config=config)

    return DiffusionDefendedClassifier(
        denoiser=denoiser,
        inr_builder=inr_builder,
        classifier=classifier,
        mode=mode,
    )
