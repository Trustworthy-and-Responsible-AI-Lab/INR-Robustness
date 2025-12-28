"""
Defense mechanisms for INR-based classifiers.

This module provides various defense strategies:
1. Gaussian Noise: Randomized smoothing defense
2. Diffusion Denoising: Purification using diffusion models
3. Adversarial Training: Training with adversarial examples

Usage:
    from defences import (
        GaussianNoiseDefense,
        GaussianDefendedClassifier,
        DiffusionDenoiser,
        EmbeddingSpaceAT,
        FullPipelineAT,
    )
"""

from .gaussian_noise import (
    GaussianNoiseDefense,
    GaussianDefendedClassifier,
    GaussianDefendedNFN,
    GaussianDefendedNFT,
    create_defended_model,
)

from .adversarial_training import (
    ATConfig,
    EmbeddingSpacePGD,
    EmbeddingSpaceAT,
    WeightSpacePGD,
    FullPipelineAT,
    FullPipelineATWithPGDWSFeat,
    create_at_trainer,
)

from .diffusion_denoiser import (
    DiffusionConfig,
    DiffusionDenoiser,
    DiffusionDefendedClassifier,
    DiffusionRobustModelMultiDataset,
    create_diffusion_defense,
)

# Keep existing imports for backward compatibility (optional - may fail with newer scipy)
try:
    from .core import Smooth
except ImportError as e:
    Smooth = None
    print(f"Warning: Could not import Smooth from core.py: {e}")

try:
    from .DRM import DiffusionRobustModel
except ImportError as e:
    DiffusionRobustModel = None
    print(f"Warning: Could not import DiffusionRobustModel from DRM.py: {e}")

__all__ = [
    # Gaussian Noise Defense
    'GaussianNoiseDefense',
    'GaussianDefendedClassifier',
    'GaussianDefendedNFN',
    'GaussianDefendedNFT',
    'create_defended_model',
    # Adversarial Training
    'ATConfig',
    'EmbeddingSpacePGD',
    'EmbeddingSpaceAT',
    'WeightSpacePGD',
    'FullPipelineAT',
    'FullPipelineATWithPGDWSFeat',
    'create_at_trainer',
    # Diffusion Denoising
    'DiffusionConfig',
    'DiffusionDenoiser',
    'DiffusionDefendedClassifier',
    'DiffusionRobustModelMultiDataset',
    'create_diffusion_defense',
    # Legacy (may be None if import fails)
    'Smooth',
    'DiffusionRobustModel',
]
