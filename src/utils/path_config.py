"""
Centralized path configuration for INR-Robustness project.

Provides standardized paths for:
- Model checkpoints (attacks, basemodels)
- Training outputs (plots, logs)
- Data (siren weights, raw data)
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from pathlib import Path


# Default base path - can be overridden via environment variable
DEFAULT_BASE_PATH = os.environ.get(
    "INR_ROBUSTNESS_BASE_PATH",
    "/mnt/data0/jayoung/INR-Robustness"
)


@dataclass
class PathConfig:
    """
    Centralized path configuration for INR-Robustness project.

    Directory structure:
    {base_path}/
    ├── attacks/
    │   ├── checkpoints/
    │   │   ├── hypernet/{dataset}/
    │   │   ├── surrogate/
    │   │   │   ├── i2i_fd/{dataset}_{victim}/
    │   │   │   ├── i2i_naive/{dataset}_{victim}/
    │   │   │   ├── i2e_fd/{dataset}/
    │   │   │   └── i2e_naive/{dataset}/
    │   │   └── transfer/{dataset}/
    │   └── plots/
    │       └── {attack_type}/{dataset}/
    ├── basemodels/
    │   └── {model}/{dataset}/
    │       ├── inr2array/
    │       ├── classifier/
    │       └── .hydra/
    ├── siren/
    │   └── siren_{dataset}_wts/
    └── raw/

    Attributes:
        base_path: Root directory for all project data
    """

    base_path: str = field(default_factory=lambda: DEFAULT_BASE_PATH)

    def __post_init__(self):
        """Validate and normalize base path."""
        self.base_path = os.path.expanduser(self.base_path)
        self.base_path = os.path.abspath(self.base_path)

    # =========================================================================
    # Attack Checkpoint Paths
    # =========================================================================

    def get_attack_checkpoint_dir(
        self,
        attack_type: str,
        dataset: str,
        victim_model: Optional[str] = None,
        inr_params: Optional[Any] = None,
        latent_dim: Optional[int] = None,
        extra_aug: Optional[int] = None,
        **kwargs,
    ) -> str:
        """
        Get checkpoint directory for a specific attack type.

        Args:
            attack_type: Attack type (i2i-fd, i2i-naive, i2e-fd, i2e-naive,
                        i2i-hypernet, gaussian, transfer, e2e)
            dataset: Dataset name (mnist, fashion, cifar)
            victim_model: Victim model name (nft, nfn, scalegmn, dws, mwt)
            **kwargs: Additional parameters for path generation (e.g., lr, lam_emb)

        Returns:
            Path to checkpoint directory
        """
        attack_type_lower = attack_type.lower()

        # Handle None inr_params with default base config
        if inr_params is not None:
            inr_name = f"depth{inr_params.depth}_width{inr_params.width}_scale{inr_params.scale}"
        else:
            inr_name = "depth1_width32_scale30"  # default base config

        if attack_type_lower == "i2i-hypernet":
            # Hypernet attack checkpoints
            subdir = f"{dataset}_{victim_model}" if victim_model else dataset
            path = os.path.join(
                self.base_path, "attacks", "checkpoints",
                "surrogate", "i2i_hyper", subdir
            )
            # return os.path.join(
            #     self.base_path, "attacks", "checkpoints",
            #     "hypernet", dataset
            # )

        elif attack_type_lower == "i2i-fd":
            # I2I FD surrogate checkpoints
            subdir = f"{dataset}_{victim_model}" if victim_model else dataset
            path = os.path.join(
                self.base_path, "attacks", "checkpoints",
                "surrogate", "i2i_fd", subdir
            )

        elif attack_type_lower == "i2i-naive":
            # I2I Naive surrogate checkpoints
            subdir = f"{dataset}_{victim_model}" if victim_model else dataset
            path =  os.path.join(
                self.base_path, "attacks", "checkpoints",
                "surrogate", "i2i_naive", subdir
            )

        elif attack_type_lower == "i2e-fd":
            # I2E FD surrogate checkpoints (only works with nft)
            subdir = f"{dataset}_{victim_model}" if victim_model else dataset
            path =  os.path.join(
                self.base_path, "attacks", "checkpoints",
                "surrogate", "i2e_fd", subdir
            )

        elif attack_type_lower == "i2e-naive":
            # I2E Naive surrogate checkpoints (only works with nft)
            subdir = f"{dataset}_{victim_model}" if victim_model else dataset

            path =  os.path.join(
                self.base_path, "attacks", "checkpoints",
                "surrogate", "i2e_naive", subdir
            )

        elif attack_type_lower == "transfer":
            path =  os.path.join(
                self.base_path, "attacks", "checkpoints",
                "transfer", dataset
            )

        elif attack_type_lower in ("gaussian", "e2e"):
            # These attacks don't have trained models
            path =  os.path.join(
                self.base_path, "attacks", "checkpoints",
                attack_type_lower, dataset
            )

        else:
            # Generic fallback
            path =  os.path.join(
                self.base_path, "attacks", "checkpoints",
                attack_type_lower.replace("-", "_"), dataset
            )

        if inr_name != "depth1_width32_scale30": # base
            path = os.path.join(path, inr_name)

        if latent_dim is not None and latent_dim != 256 and attack_type_lower not in ("gaussian", "transfer", "e2e"):
            path = os.path.join(path, f"latent_dim_{latent_dim}")

        if extra_aug is not None and extra_aug > 0 and attack_type_lower not in ("gaussian", "transfer", "e2e"):
            path = os.path.join(path, f"extra_aug_{extra_aug}")

        return path

    def get_attack_checkpoint_path(
        self,
        attack_type: str,
        dataset: str,
        victim_model: Optional[str] = None,
        checkpoint_name: Optional[str] = None,
        inr_params: Optional[Any] = None,
        latent_dim: Optional[int] = None,
        extra_aug: Optional[int] = None,
        **kwargs,
    ) -> str:
        """
        Get full path to a specific checkpoint file.

        Args:
            attack_type: Attack type
            dataset: Dataset name
            victim_model: Victim model name
            checkpoint_name: Override checkpoint filename
            **kwargs: Additional parameters

        Returns:
            Full path to checkpoint file
        """
        ckpt_dir = self.get_attack_checkpoint_dir(
            attack_type=attack_type,
            dataset=dataset,
            victim_model=victim_model,
            inr_params=inr_params,
            latent_dim=latent_dim,
            extra_aug=extra_aug,
            **kwargs,
        )

        # Determine checkpoint filename
        if checkpoint_name:
            filename = checkpoint_name
        elif attack_type.lower() == "i2i-hypernet":
            filename = "checkpoints/model_final.pth"
        elif attack_type.lower() in ("i2i-fd", "i2i-naive", "i2e-fd", "i2e-naive"):
            filename = "best_surrogate.pt"
        elif attack_type.lower() == "transfer":
            filename = f"{dataset}.pth"
        else:
            filename = "best.pt"

        return os.path.join(ckpt_dir, filename)

    def ensure_attack_checkpoint_dir(
        self,
        attack_type: str,
        dataset: str,
        victim_model: Optional[str] = None,
        inr_params: Optional[Any] = None,
        latent_dim: Optional[int] = None,
        extra_aug: Optional[int] = None,
        surrogate_arch: Optional[str] = None,
        **kwargs,
    ) -> str:
        """
        Get checkpoint directory and create it if it doesn't exist.

        Returns:
            Path to checkpoint directory (guaranteed to exist)
        """
        ckpt_dir = self.get_attack_checkpoint_dir(
            attack_type=attack_type,
            dataset=dataset,
            victim_model=victim_model,
            inr_params=inr_params,
            latent_dim=latent_dim,
            extra_aug=extra_aug,
            surrogate_arch=surrogate_arch,
            **kwargs,
        )
        os.makedirs(ckpt_dir, exist_ok=True)
        return ckpt_dir

    # =========================================================================
    # Attack Plot/Output Paths
    # =========================================================================

    def get_attack_plot_dir(
        self,
        attack_type: str,
        dataset: str,
        victim_model: Optional[str] = None,
    ) -> str:
        """
        Get plot output directory for an attack.

        Args:
            attack_type: Attack type
            dataset: Dataset name
            victim_model: Optional victim model for subdirectory

        Returns:
            Path to plot directory
        """
        attack_type_normalized = attack_type.lower().replace("-", "_")

        if victim_model:
            return os.path.join(
                self.base_path, "attacks", "plots",
                attack_type_normalized, dataset, victim_model
            )
        return os.path.join(
            self.base_path, "attacks", "plots",
            attack_type_normalized, dataset
        )

    def ensure_attack_plot_dir(
        self,
        attack_type: str,
        dataset: str,
        victim_model: Optional[str] = None,
    ) -> str:
        """
        Get plot directory and create it if it doesn't exist.

        Returns:
            Path to plot directory (guaranteed to exist)
        """
        plot_dir = self.get_attack_plot_dir(
            attack_type=attack_type,
            dataset=dataset,
            victim_model=victim_model,
        )
        os.makedirs(plot_dir, exist_ok=True)
        return plot_dir

    # =========================================================================
    # Base Model Paths
    # =========================================================================

    def get_basemodel_dir(
        self,
        model: str,
        dataset: str,
        inr_config: Optional[Any] = None,
        latent_dim: Optional[int] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """
        Get base model directory.

        Args:
            model: Model name (nft, nfn, scalegmn, dws, mwt)
            dataset: Dataset name
            inr_config: Optional INRConfig object or dict for ablation studies

        Returns:
            Path to base model directory

        Directory structure:
            Standard: basemodels/{model}/{dataset}/
            Ablation: basemodels/{model}/{dataset}/inr_depth{d}_width{w}_scale{s}/
        """
        base_dir = os.path.join(self.base_path, "basemodels", model, dataset)

        # If INR config provided and not default, add INR subdirectory
        if inr_config is not None:
            inr_subdir = self._get_inr_config_subdir(inr_config)
            if inr_subdir:
                base_dir = os.path.join(base_dir, inr_subdir)

        if latent_dim is not None and latent_dim != 256:
            base_dir = os.path.join(base_dir, f"latent_dim_{latent_dim}")

        if extra_aug is not None and extra_aug != 0:
            base_dir = os.path.join(base_dir, f"extra_aug_{extra_aug}")

        return base_dir

    def _get_inr_config_subdir(self, inr_config: Any) -> Optional[str]:
        """
        Get INR config subdirectory name for ablation studies.

        Args:
            inr_config: INRConfig object or dict with depth, width, scale

        Returns:
            Subdirectory name like "inr_depth2_width64_scale30" or None for default config
        """
        # Extract config values (handle both object and dict)
        if hasattr(inr_config, 'depth'):
            depth = inr_config.depth
            width = inr_config.width
            scale = inr_config.scale
            inr_type = getattr(inr_config, 'inr_type', 'siren')
        elif isinstance(inr_config, dict):
            depth = inr_config.get('depth', 1)
            width = inr_config.get('width', 32)
            scale = inr_config.get('scale', 30)
            inr_type = inr_config.get('inr_type', 'siren')
        else:
            return None

        # Handle FFN type
        if inr_type == "ffn":
            return "ffn"

        # Check if using default config (no subdirectory needed)
        if depth == 1 and width == 32 and scale == 30:
            return None

        # Return subdirectory for non-default configs
        return f"inr_depth{depth}_width{width}_scale{int(scale)}"

    def get_inr2array_dir(
        self,
        model: str,
        dataset: str,
        inr_config: Optional[Any] = None,
        latent_dim: Optional[int] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """Get inr2array model directory (for NFT)."""
        return os.path.join(
            self.get_basemodel_dir(model, dataset, inr_config, latent_dim, extra_aug),
            "inr2array"
        )

    def get_classifier_dir(
        self,
        model: str,
        dataset: str,
        inr_config: Optional[Any] = None,
        latent_dim: Optional[int] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """Get classifier directory."""
        return os.path.join(
            self.get_basemodel_dir(model, dataset, inr_config, latent_dim, extra_aug),
            "classifier"
        )

    def get_basemodel_checkpoint(
        self,
        model: str,
        dataset: str,
        checkpoint_name: str = "best.pt",
        inr_config: Optional[Any] = None,
        latent_dim: Optional[int] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """
        Get path to a base model checkpoint.

        Args:
            model: Model name
            dataset: Dataset name
            checkpoint_name: Checkpoint filename
            inr_config: Optional INRConfig for ablation studies

        Returns:
            Path to checkpoint file
        """
        return os.path.join(
            self.get_basemodel_dir(model, dataset, inr_config, latent_dim, extra_aug),
            checkpoint_name
        )

    def get_embedding_path(
        self,
        model: str,
        dataset: str,
        inr_config: Optional[Any] = None,
        latent_dim: Optional[int] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """Get path to inr2array model checkpoint."""
        if model == "nft":
            return os.path.join(
                self.get_inr2array_dir(model, dataset, inr_config, latent_dim, extra_aug),
                "embeddings.pt"
            )
        elif model == "inr2vec":
            return os.path.join(
                self.get_basemodel_dir(model, dataset, inr_config, latent_dim, extra_aug=extra_aug),
                "embeddings", "embeddings.pt"
            )

    def get_inr2array_checkpoint(
        self,
        model: str,
        dataset: str,
        inr_config: Optional[Any] = None,
        latent_dim: Optional[int] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """Get path to inr2array model checkpoint."""
        return os.path.join(
            self.get_inr2array_dir(model, dataset, inr_config, latent_dim, extra_aug),
            "best_nfnet.pt"
        )

    def get_classifier_checkpoint(
        self,
        model: str,
        dataset: str,
        inr_config: Optional[Any] = None,
        latent_dim: Optional[int] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """Get path to classifier checkpoint."""
        return os.path.join(
            self.get_classifier_dir(model, dataset, inr_config, latent_dim, extra_aug),
            "best.pt"
        )

    # =========================================================================
    # INR2Vec Specific Paths
    # =========================================================================

    def get_inr2vec_encoder_dir(
        self,
        dataset: str,
        inr_config: Optional[Any] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """Get INR2Vec encoder directory."""
        return os.path.join(
            self.get_basemodel_dir("inr2vec", dataset, inr_config, extra_aug=extra_aug),
            "encoder"
        )

    def get_inr2vec_encoder_checkpoint(
        self,
        dataset: str,
        inr_config: Optional[Any] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """Get path to INR2Vec encoder checkpoint."""
        return os.path.join(
            self.get_inr2vec_encoder_dir(dataset, inr_config, extra_aug),
            "ckpts", "best.pt"
        )

    def get_inr2vec_classifier_dir(
        self,
        dataset: str,
        inr_config: Optional[Any] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """Get INR2Vec classifier directory."""
        return os.path.join(
            self.get_basemodel_dir("inr2vec", dataset, inr_config, extra_aug=extra_aug),
            "classifier"
        )

    def get_inr2vec_classifier_checkpoint(
        self,
        dataset: str,
        inr_config: Optional[Any] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """Get path to INR2Vec classifier checkpoint."""
        return os.path.join(
            self.get_inr2vec_classifier_dir(dataset, inr_config, extra_aug),
            "ckpts", "best.pt"
        )

    def get_inr2vec_embeddings_path(
        self,
        dataset: str,
        inr_config: Optional[Any] = None,
        extra_aug: Optional[int] = None,
    ) -> str:
        """Get path to INR2Vec embeddings file."""
        return os.path.join(
            self.get_basemodel_dir("inr2vec", dataset, inr_config, extra_aug=extra_aug),
            "embeddings", "embeddings.pt"
        )

    # =========================================================================
    # Siren/INR Paths
    # =========================================================================

    def get_siren_dir(
        self,
        dataset: str,
        prefix: str = "randinit_smaller",
        inr_config: Optional[Any] = None,
    ) -> str:
        """
        Get siren weights directory.

        Args:
            dataset: Dataset name
            prefix: Siren prefix (default: "randinit_smaller")
            inr_config: Optional INRConfig object or dict with depth, width, scale

        Returns:
            Path to siren weights directory
        """
        # If inr_config provided, use it to determine path
        if inr_config is not None:
            return self._get_siren_dir_from_inr_config(dataset, inr_config)

        # Default path structure (sirens is the canonical location)
        return os.path.join(
            self.base_path, "sirens",
            f"siren_{dataset}_wts"
        )

    def _get_siren_dir_from_inr_config(
        self,
        dataset: str,
        inr_config: Any,
    ) -> str:
        """
        Get siren directory based on INR configuration.

        Supports ablation studies with different SIREN architectures.

        Args:
            dataset: Dataset name
            inr_config: INRConfig object or dict with depth, width, scale

        Returns:
            Path to siren weights directory for this INR config
        """
        # Extract config values (handle both object and dict)
        if hasattr(inr_config, 'depth'):
            depth = inr_config.depth
            width = inr_config.width
            scale = inr_config.scale
            inr_type = getattr(inr_config, 'inr_type', 'siren')
        elif isinstance(inr_config, dict):
            depth = inr_config.get('depth', 1)
            width = inr_config.get('width', 32)
            scale = inr_config.get('scale', 30)
            inr_type = inr_config.get('inr_type', 'siren')
        else:
            raise ValueError(f"inr_config must be INRConfig object or dict, got {type(inr_config)}")

        # Handle FFN type
        if inr_type == "ffn":
            return os.path.join(self.base_path, "ffns", dataset)

        # Handle SIREN type
        # Check if using default config (no ablation)
        if depth == 1 and width == 32 and scale == 30:
            # Use standard siren path for default config
            return os.path.join(
                self.base_path, "sirens",
                f"siren_{dataset}_wts"
            )
        else:
            # Use ablation path for non-default configs
            config_dir = f"depth{depth}_width{width}_scale{scale}"
            return os.path.join(
                self.base_path, "sirens", "ablation_siren",
                config_dir, dataset
            )

    def get_inr_architecture_params(self, inr_config: Optional[Any] = None) -> Dict[str, Any]:
        """
        Get INR architecture parameters from config.

        Args:
            inr_config: INRConfig object or dict with depth, width, scale

        Returns:
            Dictionary with hidden_layers, hidden_features, first_omega_0
        """
        if inr_config is None:
            # Default SIREN parameters
            return {
                "hidden_layers": 1,
                "hidden_features": 32,
                "first_omega_0": 30.0,
                "hidden_omega_0": 30.0,
            }

        # Extract config values (handle both object and dict)
        if hasattr(inr_config, 'depth'):
            depth = inr_config.depth
            width = inr_config.width
            scale = inr_config.scale
        elif isinstance(inr_config, dict):
            depth = inr_config.get('depth', 1)
            width = inr_config.get('width', 32)
            scale = inr_config.get('scale', 30)
        else:
            raise ValueError(f"inr_config must be INRConfig object or dict, got {type(inr_config)}")

        return {
            "hidden_layers": depth,
            "hidden_features": width,
            "first_omega_0": float(scale),
            "hidden_omega_0": float(scale),  # Same as first_omega_0 for SIREN
        }

    # =========================================================================
    # Raw Data Paths
    # =========================================================================

    def get_raw_data_dir(self) -> str:
        """Get raw data directory."""
        return os.path.join(self.base_path, "raw")

    # =========================================================================
    # Experiment Output Paths
    # =========================================================================

    def get_experiment_dir(self, experiment_name: str) -> str:
        """Get experiment output directory."""
        return os.path.join(self.base_path, "experiments", "outputs", experiment_name)

    def get_experiment_results_path(self, experiment_name: str) -> str:
        """Get path to experiment results CSV."""
        return os.path.join(
            self.get_experiment_dir(experiment_name),
            "results.csv"
        )

    def get_experiment_checkpoint_path(self, experiment_name: str) -> str:
        """Get path to experiment progress checkpoint."""
        return os.path.join(
            self.get_experiment_dir(experiment_name),
            ".checkpoints",
            f"{experiment_name}_progress.json"
        )

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def exists(self, path: str) -> bool:
        """Check if a path exists."""
        return os.path.exists(path)

    def __repr__(self) -> str:
        return f"PathConfig(base_path='{self.base_path}')"


# Global default instance for convenience
_default_paths: Optional[PathConfig] = None


def get_path_config(base_path: Optional[str] = None) -> PathConfig:
    """
    Get the global PathConfig instance.

    Args:
        base_path: Optional base path override

    Returns:
        PathConfig instance
    """
    global _default_paths

    if base_path is not None:
        return PathConfig(base_path=base_path)

    if _default_paths is None:
        _default_paths = PathConfig()

    return _default_paths
