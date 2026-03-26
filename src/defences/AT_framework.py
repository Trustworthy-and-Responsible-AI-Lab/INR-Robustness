"""
Adversarial Training Defenses for INR-based Classifiers

This module implements adversarial training defenses:
1. EmbeddingSpaceAT: Adversarial training in embedding space (NFT, INR2Vec)
2. INRSpaceAT: Adversarial training in INR/weight space with ICOP projection

References:
- Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks" (2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Callable, Union
from dataclasses import dataclass
from attacks.torchattacks.attacks.pgd import PGD
from attacks.torchattacks.attacks.pgdwsfeat import PGDWSFeat
from attacks.torchattacks.attacks.pgdembedding import PGDEmbedding, compute_embedding_stats
from attacks.utils import DEFAULT_EPS, DEFAULT_EPS_STD


@dataclass
class ATConfig:
    """Configuration for adversarial training."""
    eps: float = 0.1           # Perturbation bound
    steps: int = 10            # PGD steps
    alpha: float = 0.01        # Step size (default: 2*eps/steps if None)
    lambda_adv: float = 0.5    # Weight for adversarial loss
    random_start: bool = True  # Random initialization within eps ball



class EmbeddingSpaceAT(nn.Module):
    """
    Embedding-space Adversarial Training for models with encoder+classifier architecture.

    Trains the classifier to be robust against perturbations in the
    embedding space. Supports NFT and INR2Vec models.
    """

    def __init__(
        self,
        victim_wrapper: nn.Module,
        config: Optional[ATConfig] = None,
    ):
        """
        Args:
            encoder: Encoder that produces embeddings from inputs
            classifier: Classifier head (classifies embeddings)
            config: Adversarial training configuration
        """
        super().__init__()
        self.victim_wrapper = victim_wrapper
        self.classifier = victim_wrapper.clf
        self.config = config or ATConfig()

        # Create PGD attack for embedding space
        self.pgd = PGDEmbedding(
            model=self.classifier,
            eps_std=self.config.eps,
            alpha_std=self.config.alpha,
            steps=self.config.steps,
        )

    def forward(self, inputs, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass computing both clean and adversarial predictions.

        Args:
            inputs: Input to the encoder (WeightSpaceFeatures for NFT, matrix format for INR2Vec)
            labels: True labels

        Returns:
            (clean_logits, adv_logits)
        """
        # Get clean embeddings
        with torch.no_grad():
            clean_emb = self.victim_wrapper.encode(inputs)

        # Ensure embeddings require grad for PGD
        clean_emb_for_attack = clean_emb.detach().clone()

        # Generate adversarial embeddings
        adv_emb = self.pgd(clean_emb_for_attack, labels)

        # Forward pass for clean
        clean_logits = self.classifier(clean_emb)

        # Forward pass for adversarial
        adv_logits = self.classifier(adv_emb)

        return clean_logits, adv_logits

    def train_step(
        self,
        inputs,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> dict:
        """
        Single adversarial training step.

        Args:
            inputs: Input to the encoder
            labels: True labels
            optimizer: Optimizer for model parameters

        Returns:
            Dictionary with loss values and metrics
        """
        optimizer.zero_grad()

        clean_logits, adv_logits = self.forward(inputs, labels)

        # Compute losses
        clean_loss = F.cross_entropy(clean_logits, labels)
        adv_loss = F.cross_entropy(adv_logits, labels)

        # Combined loss
        lambda_adv = self.config.lambda_adv
        total_loss = (1 - lambda_adv) * clean_loss + lambda_adv * adv_loss

        # Backward and optimize
        total_loss.backward()
        optimizer.step()

        # Compute accuracies
        with torch.no_grad():
            clean_acc = (clean_logits.argmax(1) == labels).float().mean().item()
            adv_acc = (adv_logits.argmax(1) == labels).float().mean().item()

        return {
            'total_loss': total_loss.item(),
            'clean_loss': clean_loss.item(),
            'adv_loss': adv_loss.item(),
            'clean_acc': clean_acc,
            'adv_acc': adv_acc,
        }
    

class INRSpaceAT(nn.Module):
    """
    INR/Weight-space Adversarial Training with ICOP.

    Trains the classifier to be robust against perturbations in weight space
    while respecting image-space perturbation bounds.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[ATConfig] = None,
        renderer: Callable = None,
        eps_img: float = None,
    ):
        """
        Args:
            model: Classifier model (wsfeat -> logits)
            config: Adversarial training configuration
            renderer: Function that renders INR weights to images
            eps_img: Image-space L-inf perturbation bound for ICOP
        """
        super().__init__()
        self.model = model
        self.config = config or ATConfig()
        self.renderer = renderer
        self.eps_img = eps_img

        if renderer is None:
            raise ValueError(
                "INRSpaceAT requires a renderer function for ICOP projection."
            )

        # Create INR-space PGD attack with ICOP
        self.pgd = PGDWSFeat(
            model=self.model,
            eps=self.config.eps * 2, 
            steps=self.config.steps,
            proj_mode="icop",
            renderer=renderer,
            # eps_img=self.config.eps if eps_img is None else eps_img,
        )

    def forward(
        self,
        wsfeat,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with clean and adversarial predictions.

        Args:
            wsfeat: WeightSpaceFeatures input
            labels: True labels

        Returns:
            (clean_logits, adv_logits)
        """
        # Clean forward
        clean_logits = self.model(wsfeat)

        # Generate adversarial wsfeat using ICOP
        adv_wsfeat = self.pgd(wsfeat, labels)

        # Adversarial forward
        adv_logits = self.model(adv_wsfeat)

        return clean_logits, adv_logits

    def train_step(
        self,
        wsfeat,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> dict:
        """
        Single adversarial training step.

        Args:
            wsfeat: WeightSpaceFeatures input
            labels: True labels
            optimizer: Optimizer

        Returns:
            Dictionary with loss values and metrics
        """
        optimizer.zero_grad()

        clean_logits, adv_logits = self.forward(wsfeat, labels)

        # Compute losses
        clean_loss = F.cross_entropy(clean_logits, labels)
        adv_loss = F.cross_entropy(adv_logits, labels)

        # Combined loss
        lambda_adv = self.config.lambda_adv
        total_loss = (1 - lambda_adv) * clean_loss + lambda_adv * adv_loss

        # Backward and optimize
        total_loss.backward()
        optimizer.step()

        # Compute accuracies
        with torch.no_grad():
            clean_acc = (clean_logits.argmax(1) == labels).float().mean().item()
            adv_acc = (adv_logits.argmax(1) == labels).float().mean().item()

        return {
            'total_loss': total_loss.item(),
            'clean_loss': clean_loss.item(),
            'adv_loss': adv_loss.item(),
            'clean_acc': clean_acc,
            'adv_acc': adv_acc,
        }
