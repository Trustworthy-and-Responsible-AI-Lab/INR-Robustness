"""
INR Configuration Manager for handling different SIREN configurations.

Supports ablation studies across INR hyperparameters:
- depth (hidden layers): 0, 1, 3
- width (hidden features): 16, 32, 64
- scale (first_omega_0): 10, 30, 60
- augment_count: 1, 5, 10, 20
- training_steps: variable
"""

import os
import subprocess
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path


@dataclass
class INRConfig:
    """Configuration for SIREN/FFN INR generation and lookup.

    Attributes:
        depth: Number of hidden layers (0, 1, 3)
        width: Number of hidden features per layer (16, 32, 64)
        scale: Frequency scaling factor first_omega_0 (10, 30, 60)
        augment_count: Number of augmented INRs per image (1, 5, 10, 20)
        training_steps: Number of optimization steps (default 5000)
        inr_type: Type of INR representation ("siren" or "ffn")
    """
    depth: int = 1
    width: int = 32
    scale: int = 30
    augment_count: int = 1
    training_steps: int = 5000
    inr_type: str = "siren"

    def __post_init__(self):
        """Validate configuration parameters."""
        if self.inr_type not in ["siren", "ffn"]:
            raise ValueError(f"inr_type must be 'siren' or 'ffn', got {self.inr_type}")
        # Skip SIREN-specific validation for FFN
        if self.inr_type == "siren":
            if self.depth not in [0, 1, 3]:
                raise ValueError(f"depth must be 0, 1, or 3, got {self.depth}")
            if self.width not in [16, 32, 64]:
                raise ValueError(f"width must be 16, 32, or 64, got {self.width}")
            if self.scale not in [10, 30, 60]:
                raise ValueError(f"scale must be 10, 30, or 60, got {self.scale}")
            if self.augment_count not in [1, 5, 10, 20]:
                raise ValueError(f"augment_count must be 1, 5, 10, or 20, got {self.augment_count}")

    def get_inr_path(self, base_path: str, dataset: str, prefix: str = "randinit_smaller") -> str:
        """Get path to INR weights directory.

        Args:
            base_path: Root path (e.g., /mnt/data0/jayoung/INR-Robustness)
            dataset: Dataset name (mnist, fashion, cifar)
            prefix: SIREN prefix (default: randinit_smaller)

        Returns:
            Path to INR directory following structure:
            For SIREN: {base_path}/sirens/ablation_siren/
                depth{depth}_width{width}_scale{scale}/{dataset}/
            For FFN: {base_path}/raw/ffns/{dataset}/
        """
        # Handle FFN type
        if self.inr_type == "ffn":
            return os.path.join(base_path, "ffns", dataset)

        # Handle SIREN type
        # Check if using default config (no ablation)
        if self.depth == 1 and self.width == 32 and self.scale == 30:
            # Use standard siren path for default config
            siren_root = os.path.join(base_path, "sirens", f"siren_{dataset}_wts")
        else:
            # Use ablation path for non-default configs
            config_dir = f"depth{self.depth}_width{self.width}_scale{self.scale}"
            siren_root = os.path.join(
                base_path, "sirens", "ablation_siren", config_dir, dataset
            )

        return siren_root

    def ensure_inrs_exist(self, base_path: str, dataset: str,
                         prefix: str = "randinit_smaller") -> bool:
        """Check if INRs exist for this configuration.

        Args:
            base_path: Root path
            dataset: Dataset name
            prefix: SIREN prefix (ignored for FFN)

        Returns:
            True if INRs exist, False otherwise
        """
        inr_path = self.get_inr_path(base_path, dataset, prefix)

        # Check if directory exists and contains label subdirectories
        if not os.path.exists(inr_path):
            return False

        # For FFN, check for ffn_{label}s directories
        if self.inr_type == "ffn":
            expected_labels = [f"ffn_{i}s" for i in range(10)]
        # For default SIREN config, check standard structure
        elif self.depth == 1 and self.width == 32 and self.scale == 30:
            # Check for label directories (e.g., randinit_smaller_0s, ..., randinit_smaller_9s)
            expected_labels = [f"{prefix}_{i}s" for i in range(10)]
        else:
            # For ablation configs, same structure
            expected_labels = [f"{prefix}_{i}s" for i in range(10)]

        # Check if at least some label directories exist
        existing_labels = [
            d for d in os.listdir(inr_path)
            if os.path.isdir(os.path.join(inr_path, d)) and d in expected_labels
        ]

        return len(existing_labels) > 0

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "depth": self.depth,
            "width": self.width,
            "scale": self.scale,
            "augment_count": self.augment_count,
            "training_steps": self.training_steps,
            "inr_type": self.inr_type,
        }

    @classmethod
    def from_dict(cls, config_dict: dict) -> "INRConfig":
        """Create INRConfig from dictionary."""
        return cls(**config_dict)

    def __str__(self) -> str:
        """String representation."""
        if self.inr_type == "ffn":
            return f"FFN(aug={self.augment_count})"
        return f"INR(d={self.depth}, w={self.width}, s={self.scale}, aug={self.augment_count})"


class INRConfigManager:
    """Manager for INR configurations and generation.

    Provides utilities for:
    - Validating INR existence
    - Generating missing INRs on-demand
    - Managing INR paths across experiments
    """

    def __init__(self, base_path: str):
        """Initialize manager.

        Args:
            base_path: Root path for INR data
        """
        self.base_path = base_path
        self.inr_generator_script = os.path.join(
            base_path, "src", "inr", "launch_make_inr.py"
        )

    def validate_config(self, config: INRConfig, dataset: str) -> tuple[bool, Optional[str]]:
        """Validate that INRs exist for a configuration.

        Args:
            config: INR configuration
            dataset: Dataset name

        Returns:
            (exists, error_message) tuple
        """
        exists = config.ensure_inrs_exist(self.base_path, dataset)

        if not exists:
            inr_path = config.get_inr_path(self.base_path, dataset)
            error_msg = (
                f"INRs not found for {config} on {dataset}\n"
                f"Expected path: {inr_path}\n"
                f"Please generate INRs using launch_make_inr.py"
            )
            return False, error_msg

        return True, None

    def generate_inrs(self, config: INRConfig, dataset: str,
                     gpu_id: int = 0, augment: bool = False) -> bool:
        """Generate INRs for a configuration (wrapper around launch_make_inr.py).

        Args:
            config: INR configuration
            dataset: Dataset name (mnist, fashion, cifar)
            gpu_id: GPU device ID
            augment: Whether to generate augmented INRs

        Returns:
            True if successful, False otherwise
        """
        if not os.path.exists(self.inr_generator_script):
            print(f"Error: INR generator script not found: {self.inr_generator_script}")
            return False

        # Build command
        cmd = [
            "python",
            self.inr_generator_script,
            "--data_name", dataset,
            "--hidden_layers", str(config.depth),
            "--hidden_features", str(config.width),
            "--first_omega_0", str(config.scale),
            "--total_steps", str(config.training_steps),
            "--augment", str(augment).lower(),
        ]

        # Set CUDA_VISIBLE_DEVICES
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        print(f"Generating INRs for {config} on {dataset}...")
        print(f"Command: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            print(f"Successfully generated INRs")
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error generating INRs: {e}")
            print(f"Stdout: {e.stdout}")
            print(f"Stderr: {e.stderr}")
            return False

    def get_all_configs(self) -> list[INRConfig]:
        """Get all standard ablation configurations.

        Returns:
            List of INRConfig objects for standard ablations
        """
        configs = []

        # Default config
        configs.append(INRConfig(depth=1, width=32, scale=30))

        # Width ablation
        for width in [16, 32, 64]:
            configs.append(INRConfig(depth=1, width=width, scale=30))

        # Depth ablation
        for depth in [0, 1, 3]:
            configs.append(INRConfig(depth=depth, width=32, scale=30))

        # Scale ablation
        for scale in [10, 30, 60]:
            configs.append(INRConfig(depth=1, width=32, scale=scale))

        # Remove duplicates (default appears in multiple ablations)
        unique_configs = list({str(cfg): cfg for cfg in configs}.values())

        return unique_configs
