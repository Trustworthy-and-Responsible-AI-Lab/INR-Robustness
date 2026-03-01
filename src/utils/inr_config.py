import os
from dataclasses import dataclass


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
    prefix: str | None = None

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
            
    
    def get_inr_path(self, base_path: str, dataset: str) -> str:
        if self.inr_type == "ffn":
            return os.path.join(base_path, "assets", "ffns", dataset)

        config_dir = f"depth{self.depth}_width{self.width}_scale{self.scale}"
        return os.path.join(base_path, "assets", "sirens", config_dir, dataset)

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
        return f"INR(d={self.depth}, w={self.width}, s={self.scale}, aug={self.augment_count}, type={self.inr_type}, prefix={self.prefix})"
