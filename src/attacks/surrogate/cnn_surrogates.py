"""
CNN-based Surrogate Models for I2I and I2E Attacks.

These models predict INR weights (I2I) or embeddings (I2E) directly from images
using convolutional neural networks with >15M parameters.

Architectures:
- I2ICNN: Image -> INR weights (for i2i-naive, i2i-fd attacks)
- I2ECNN: Image -> Embedding (for i2e-naive, i2e-fd attacks)
- ResNetSurrogate: ResNet-based backbone for both tasks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import numpy as np


class ResidualBlock(nn.Module):
    """Basic residual block with two conv layers."""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class CNNBackbone(nn.Module):
    """
    CNN backbone for surrogate models.

    Architecture designed to have ~15M parameters with configurable output.
    """
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 56,
        num_blocks: List[int] = [2, 3, 3, 2],  # Balanced for ~15M
        feature_dim: int = 1536,
    ):
        super().__init__()
        self.in_channels = base_channels

        # Initial conv layer
        self.conv1 = nn.Conv2d(in_channels, base_channels, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        # Residual layers with increasing channels
        self.layer1 = self._make_layer(base_channels, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(base_channels * 2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(base_channels * 4, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(base_channels * 8, num_blocks[3], stride=2)

        # Global average pooling and feature projection
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base_channels * 8, feature_dim)

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(ResidualBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class I2ICNN(nn.Module):
    """
    CNN surrogate for Image-to-INR (I2I) attacks.

    Predicts flattened INR weights from input images.
    Architecture: CNN backbone -> MLP head -> INR weights

    Parameters: ~15M with default settings
    """
    def __init__(
        self,
        in_channels: int = 3,
        out_features: int = 1251,  # Total INR params (e.g., 1251 for depth=1, width=32)
        base_channels: int = 56,
        num_blocks: List[int] = [2, 3, 3, 2],
        feature_dim: int = 1536,
        head_hidden_dims: List[int] = [1536, 768],
    ):
        """
        Args:
            in_channels: Input image channels (1 for MNIST, 3 for CIFAR)
            out_features: Total number of INR parameters to predict
            base_channels: Base channel count for CNN
            num_blocks: Number of residual blocks per layer
            feature_dim: Dimension of backbone output features
            head_hidden_dims: Hidden dimensions for MLP head
        """
        super().__init__()

        self.backbone = CNNBackbone(
            in_channels=in_channels,
            base_channels=base_channels,
            num_blocks=num_blocks,
            feature_dim=feature_dim,
        )

        # MLP head for INR weight prediction
        head_layers = []
        prev_dim = feature_dim
        for hidden_dim in head_hidden_dims:
            head_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            ])
            prev_dim = hidden_dim
        head_layers.append(nn.Linear(prev_dim, out_features))

        self.head = nn.Sequential(*head_layers)

        # Store shapes for param count logging
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input images (B, C, H, W) in [-1, 1] range

        Returns:
            Flattened INR weights (B, out_features)
        """
        features = self.backbone(x)
        return self.head(features)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class I2ECNN(nn.Module):
    """
    CNN surrogate for Image-to-Embedding (I2E) attacks.

    Predicts embeddings from input images (for NFT/INR2Vec attacks).
    Architecture: CNN backbone -> MLP head -> Embedding

    Parameters: ~15M with default settings
    """
    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 4096,  # NFT: 16*256=4096, INR2Vec: configurable
        base_channels: int = 48,
        num_blocks: List[int] = [2, 2, 3, 2],
        feature_dim: int = 1024,
        head_hidden_dims: List[int] = [1024],
    ):
        """
        Args:
            in_channels: Input image channels
            embed_dim: Output embedding dimension
            base_channels: Base channel count for CNN
            num_blocks: Number of residual blocks per layer
            feature_dim: Dimension of backbone output features
            head_hidden_dims: Hidden dimensions for MLP head
        """
        super().__init__()

        self.backbone = CNNBackbone(
            in_channels=in_channels,
            base_channels=base_channels,
            num_blocks=num_blocks,
            feature_dim=feature_dim,
        )

        # MLP head for embedding prediction
        head_layers = []
        prev_dim = feature_dim
        for hidden_dim in head_hidden_dims:
            head_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            ])
            prev_dim = hidden_dim
        head_layers.append(nn.Linear(prev_dim, embed_dim))

        self.head = nn.Sequential(*head_layers)
        self.embed_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input images (B, C, H, W) in [-1, 1] range

        Returns:
            Embeddings (B, embed_dim)
        """
        features = self.backbone(x)
        return self.head(features)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class VGGStyleSurrogate(nn.Module):
    """
    VGG-style CNN surrogate with >15M parameters.

    Simpler architecture than ResNet but more parameters due to fully connected layers.
    Can be used for both I2I and I2E tasks.
    """
    def __init__(
        self,
        in_channels: int = 3,
        out_features: int = 1251,
        image_size: int = 32,
    ):
        super().__init__()

        # VGG-style convolutional layers
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 4
            nn.Conv2d(256, 384, 3, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, 3, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 5
            nn.Conv2d(384, 384, 3, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, 3, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        # Fully connected layers for ~15M params
        self.classifier = nn.Sequential(
            nn.Linear(384, 1536),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1536, 1536),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1536, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class UNetStyleSurrogate(nn.Module):
    """
    U-Net style surrogate that preserves spatial information.

    Uses encoder-decoder architecture with skip connections.
    Output is spatially pooled to produce flat INR weights or embeddings.

    Parameters: ~15M with default settings
    """
    def __init__(
        self,
        in_channels: int = 3,
        out_features: int = 1251,
        base_channels: int = 40,
    ):
        super().__init__()

        # Encoder
        self.enc1 = self._double_conv(in_channels, base_channels)
        self.enc2 = self._double_conv(base_channels, base_channels * 2)
        self.enc3 = self._double_conv(base_channels * 2, base_channels * 4)
        self.enc4 = self._double_conv(base_channels * 4, base_channels * 8)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = self._double_conv(base_channels * 8, base_channels * 16)

        # Decoder (without upsampling - we just want features)
        self.dec4 = self._double_conv(base_channels * 16 + base_channels * 8, base_channels * 8)
        self.dec3 = self._double_conv(base_channels * 8 + base_channels * 4, base_channels * 4)
        self.dec2 = self._double_conv(base_channels * 4 + base_channels * 2, base_channels * 2)
        self.dec1 = self._double_conv(base_channels * 2 + base_channels, base_channels)

        # Global pooling and output head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Linear(base_channels, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1024, out_features),
        )

        # Upsampling for decoder
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def _double_conv(self, in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder with skip connections
        d4 = self.dec4(torch.cat([self.up(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))

        # Global pool and head
        features = self.global_pool(d1)
        features = torch.flatten(features, 1)
        return self.head(features)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_cnn_surrogate(
    surrogate_type: str,
    in_channels: int,
    out_features: int,
    **kwargs
) -> nn.Module:
    """
    Factory function to create CNN surrogate models.

    Args:
        surrogate_type: 'resnet', 'vgg', or 'unet'
        in_channels: Input image channels
        out_features: Output dimension (INR params or embedding dim)
        **kwargs: Additional arguments for specific architectures

    Returns:
        CNN surrogate model
    """
    if surrogate_type == 'resnet':
        return I2ICNN(
            in_channels=in_channels,
            out_features=out_features,
            **kwargs
        )
    elif surrogate_type == 'vgg':
        return VGGStyleSurrogate(
            in_channels=in_channels,
            out_features=out_features,
            **kwargs
        )
    elif surrogate_type == 'unet':
        return UNetStyleSurrogate(
            in_channels=in_channels,
            out_features=out_features,
            **kwargs
        )
    else:
        raise ValueError(f"Unknown surrogate type: {surrogate_type}. Choose from 'resnet', 'vgg', 'unet'")


# Wrapper classes for compatibility with existing training scripts

class I2ICNNWrapper(nn.Module):
    """
    Wrapper for I2ICNN that matches the interface expected by train_surrogate_i2i.py.

    Takes flattened image input (B, H*W*C) and returns flattened INR weights (B, total_params).
    """
    def __init__(
        self,
        in_features: int,  # H*W*C
        out_features: int,  # total INR params
        image_size: int = 32,
        in_channels: int = 3,
        surrogate_type: str = 'resnet',
    ):
        super().__init__()
        self.image_size = image_size
        self.in_channels = in_channels

        # Create underlying CNN
        self.cnn = create_cnn_surrogate(
            surrogate_type=surrogate_type,
            in_channels=in_channels,
            out_features=out_features,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Flattened image (B, H*W*C) - matches I2IMLP interface

        Returns:
            Flattened INR weights (B, total_params)
        """
        batch_size = x.shape[0]
        # Reshape to (B, C, H, W)
        x = x.view(batch_size, self.image_size, self.image_size, self.in_channels)
        x = x.permute(0, 3, 1, 2)  # (B, C, H, W)
        return self.cnn(x)

    def count_parameters(self) -> int:
        return self.cnn.count_parameters()


class I2ECNNWrapper(nn.Module):
    """
    Wrapper for I2ECNN that matches the interface expected by train_surrogate_i2e.py.

    Takes image input (B, C, H, W) and returns embeddings (B, embed_dim).
    """
    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 4096,
        surrogate_type: str = 'resnet',
    ):
        super().__init__()

        self.cnn = I2ECNN(
            in_channels=in_channels,
            embed_dim=embed_dim,
        ) if surrogate_type == 'resnet' else create_cnn_surrogate(
            surrogate_type=surrogate_type,
            in_channels=in_channels,
            out_features=embed_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Image (B, C, H, W)

        Returns:
            Embedding (B, embed_dim)
        """
        return self.cnn(x)

    def count_parameters(self) -> int:
        return self.cnn.count_parameters() if hasattr(self.cnn, 'count_parameters') else sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    # Test and print parameter counts
    print("CNN Surrogate Parameter Counts:")
    print("=" * 50)

    # Test I2ICNN (for CIFAR, depth=1, width=32 INR)
    model = I2ICNN(in_channels=3, out_features=1251)
    print(f"I2ICNN (ResNet-style): {model.count_parameters() / 1e6:.2f}M parameters")

    # Test I2ECNN
    model = I2ECNN(in_channels=3, embed_dim=4096)
    print(f"I2ECNN (ResNet-style): {model.count_parameters() / 1e6:.2f}M parameters")

    # Test VGG-style
    model = VGGStyleSurrogate(in_channels=3, out_features=1251)
    print(f"VGGStyleSurrogate: {model.count_parameters() / 1e6:.2f}M parameters")

    # Test UNet-style
    model = UNetStyleSurrogate(in_channels=3, out_features=1251)
    print(f"UNetStyleSurrogate: {model.count_parameters() / 1e6:.2f}M parameters")

    # Test wrapper
    wrapper = I2ICNNWrapper(in_features=32*32*3, out_features=1251, image_size=32, in_channels=3)
    print(f"I2ICNNWrapper: {wrapper.count_parameters() / 1e6:.2f}M parameters")

    # Test forward pass
    print("\nForward pass test:")
    x = torch.randn(4, 3, 32, 32)
    model = I2ICNN(in_channels=3, out_features=1251)
    out = model(x)
    print(f"Input: {x.shape} -> Output: {out.shape}")
