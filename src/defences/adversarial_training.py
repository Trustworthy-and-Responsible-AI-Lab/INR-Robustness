"""
Adversarial Training Defenses for INR-based Classifiers

This module implements adversarial training defenses:
1. EmbeddingSpaceAT: Adversarial training in NFT embedding space
2. FullPipelineAT: Weight-space adversarial training using PGDWSFeat

References:
- Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks" (2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Callable, Union
from dataclasses import dataclass


@dataclass
class ATConfig:
    """Configuration for adversarial training."""
    eps: float = 0.1           # Perturbation bound
    steps: int = 10            # PGD steps
    alpha: float = 0.01        # Step size (default: 2*eps/steps if None)
    lambda_adv: float = 0.5    # Weight for adversarial loss
    random_start: bool = True  # Random initialization within eps ball


class EmbeddingSpacePGD:
    """
    PGD attack in embedding space for adversarial training.

    Generates adversarial embeddings by perturbing the encoded representations.
    """

    def __init__(
        self,
        classifier: nn.Module,
        eps: float = 1.0,
        steps: int = 10,
        alpha: Optional[float] = None,
        random_start: bool = True,
        targeted: bool = False,
    ):
        """
        Args:
            classifier: Classifier head that takes embeddings as input
            eps: L-infinity perturbation bound in embedding space
            steps: Number of PGD iterations
            alpha: Step size (default: 2*eps/steps)
            random_start: Whether to start from random point in eps-ball
            targeted: Whether to perform targeted attack
        """
        self.classifier = classifier
        self.eps = eps
        self.steps = steps
        self.alpha = alpha if alpha is not None else 2 * eps / steps
        self.random_start = random_start
        self.targeted = targeted

    def __call__(
        self,
        embedding: torch.Tensor,
        labels: torch.Tensor,
        target_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate adversarial embeddings.

        Args:
            embedding: Clean embeddings (B, D) or (B, N, D)
            labels: True labels
            target_labels: Target labels for targeted attack

        Returns:
            Adversarial embeddings
        """
        return self.forward(embedding, labels, target_labels)

    def forward(
        self,
        embedding: torch.Tensor,
        labels: torch.Tensor,
        target_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Generate adversarial embeddings using PGD."""
        device = embedding.device
        labels = labels.to(device)

        # Clone and detach for perturbation
        adv_emb = embedding.clone().detach()

        # Random start
        if self.random_start:
            adv_emb = adv_emb + torch.empty_like(adv_emb).uniform_(-self.eps, self.eps)
            adv_emb = torch.clamp(adv_emb, embedding - self.eps, embedding + self.eps)

        # PGD iterations
        for _ in range(self.steps):
            adv_emb.requires_grad_(True)

            # Forward pass through classifier
            logits = self.classifier(adv_emb)
            loss = F.cross_entropy(logits, labels)

            if self.targeted and target_labels is not None:
                loss = -F.cross_entropy(logits, target_labels)

            # Backward pass
            grad = torch.autograd.grad(loss, adv_emb, retain_graph=False, create_graph=False)[0]

            # PGD step
            adv_emb = adv_emb.detach() + self.alpha * grad.sign()

            # Project back to eps-ball
            delta = torch.clamp(adv_emb - embedding, -self.eps, self.eps)
            adv_emb = embedding + delta

        return adv_emb.detach()


class EmbeddingSpaceAT(nn.Module):
    """
    Embedding-space Adversarial Training for NFT models.

    Trains the classifier to be robust against perturbations in the
    embedding space produced by the AutoEncoder.
    """

    def __init__(
        self,
        encoder: nn.Module,
        classifier: nn.Module,
        config: Optional[ATConfig] = None,
    ):
        """
        Args:
            encoder: NFT AutoEncoder (produces embeddings from WeightSpaceFeatures)
            classifier: Classifier head (classifies embeddings)
            config: Adversarial training configuration
        """
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier
        self.config = config or ATConfig()

        # Create PGD attack for embedding space
        self.pgd = EmbeddingSpacePGD(
            classifier=self.classifier,
            eps=self.config.eps,
            steps=self.config.steps,
            alpha=self.config.alpha,
            random_start=self.config.random_start,
        )

    def forward(self, wsfeat, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass computing both clean and adversarial predictions.

        Args:
            wsfeat: WeightSpaceFeatures input
            labels: True labels

        Returns:
            (clean_logits, adv_logits)
        """
        # Get clean embeddings
        with torch.no_grad():
            clean_emb = self.encoder(wsfeat)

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
        wsfeat,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> dict:
        """
        Single adversarial training step.

        Args:
            wsfeat: WeightSpaceFeatures input
            labels: True labels
            optimizer: Optimizer for model parameters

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


class WeightSpacePGD:
    """
    PGD attack in weight space (wraps PGDWSFeat for training).

    This is a simplified version for adversarial training that doesn't
    require full PGDWSFeat complexity.
    """

    def __init__(
        self,
        model: nn.Module,
        eps: float = 0.1,
        steps: int = 10,
        alpha: Optional[float] = None,
        random_start: bool = True,
        proj_mode: str = 'weight_linf',
        renderer: Optional[Callable] = None,
        eps_img: Optional[float] = None,
    ):
        """
        Args:
            model: Classifier model (wsfeat -> logits)
            eps: Weight-space L-inf perturbation bound
            steps: Number of PGD iterations
            alpha: Step size
            random_start: Random initialization
            proj_mode: Projection mode ('weight_linf', 'image_linf', 'icop')
            renderer: Renderer for image-space projection modes
            eps_img: Image-space epsilon (for icop/image_linf)
        """
        self.model = model
        self.eps = eps
        self.steps = steps
        self.alpha = alpha if alpha is not None else 2 * eps / steps
        self.random_start = random_start
        self.proj_mode = proj_mode
        self.renderer = renderer
        self.eps_img = eps_img if eps_img is not None else eps

    def __call__(self, wsfeat, labels: torch.Tensor):
        """Generate adversarial WeightSpaceFeatures."""
        return self.forward(wsfeat, labels)

    def forward(self, wsfeat, labels: torch.Tensor):
        """
        Generate adversarial WeightSpaceFeatures using PGD.

        Args:
            wsfeat: Clean WeightSpaceFeatures
            labels: True labels

        Returns:
            Adversarial WeightSpaceFeatures
        """
        from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures
        from basemodels.utils.nfn.nfn.layers import FlattenWeights, UnflattenWeights
        from basemodels.utils.nfn.nfn.common import network_spec_from_wsfeat

        device = labels.device

        # Get network spec and create flatten/unflatten ops
        net_spec = network_spec_from_wsfeat(wsfeat, set_all_dims=True)
        flattener = FlattenWeights(net_spec)
        unflattener = UnflattenWeights(net_spec)

        # Flatten weights to vector
        x_flat = flattener(wsfeat).detach().to(device)
        x_orig = x_flat.clone().detach()

        # Random start
        adv_flat = x_orig.clone()
        if self.random_start:
            adv_flat = adv_flat + torch.empty_like(adv_flat).uniform_(-self.eps, self.eps)

        # PGD iterations
        loss_fn = nn.CrossEntropyLoss()

        for _ in range(self.steps):
            adv_flat.requires_grad_(True)

            # Unflatten and forward
            adv_wsfeat = unflattener(adv_flat)
            logits = self.model(adv_wsfeat)
            loss = loss_fn(logits, labels)

            # Backward
            grad = torch.autograd.grad(loss, adv_flat, retain_graph=False, create_graph=False)[0]

            # PGD step
            adv_flat = adv_flat.detach() + self.alpha * grad.sign()

            # Project to epsilon ball (weight space)
            if self.proj_mode == 'weight_linf':
                delta = torch.clamp(adv_flat - x_orig, -self.eps, self.eps)
                adv_flat = x_orig + delta
            # For icop/image_linf, would need renderer - skip for now in training

        # Final unflatten
        adv_wsfeat = unflattener(adv_flat.detach())
        return adv_wsfeat


class FullPipelineAT(nn.Module):
    """
    Full Pipeline Adversarial Training using weight-space perturbations.

    Trains the classifier to be robust against perturbations in the
    INR weight space.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[ATConfig] = None,
        proj_mode: str = 'weight_linf',
        renderer: Optional[Callable] = None,
        eps_img: Optional[float] = None,
    ):
        """
        Args:
            model: Classifier model (wsfeat -> logits)
            config: Adversarial training configuration
            proj_mode: Projection mode for PGD
            renderer: Renderer for image-space projection
            eps_img: Image-space epsilon
        """
        super().__init__()
        self.model = model
        self.config = config or ATConfig()
        self.proj_mode = proj_mode
        self.renderer = renderer
        self.eps_img = eps_img

        # Create PGD attack
        self.pgd = WeightSpacePGD(
            model=self.model,
            eps=self.config.eps,
            steps=self.config.steps,
            alpha=self.config.alpha,
            random_start=self.config.random_start,
            proj_mode=proj_mode,
            renderer=renderer,
            eps_img=eps_img,
        )

    def forward(self, wsfeat, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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

        # Generate adversarial weights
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


class FullPipelineATWithPGDWSFeat(nn.Module):
    """
    Full Pipeline AT using the full PGDWSFeat attack.

    This uses the complete PGDWSFeat implementation with ICOP projection
    for more precise image-space bounded attacks.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[ATConfig] = None,
        renderer: Optional[Callable] = None,
        eps_img: float = 0.3,
        proj_mode: str = 'icop',
    ):
        """
        Args:
            model: Classifier model
            config: AT configuration
            renderer: INR renderer (wsfeat -> image)
            eps_img: Image-space epsilon bound
            proj_mode: PGD projection mode
        """
        super().__init__()
        self.model = model
        self.config = config or ATConfig()
        self.renderer = renderer
        self.eps_img = eps_img
        self.proj_mode = proj_mode

        # Import and create PGDWSFeat
        try:
            from attacks.torchattacks.attacks.pgdwsfeat import PGDWSFeat
            self.pgd = PGDWSFeat(
                model=model,
                eps=self.config.eps,
                alpha=self.config.alpha,
                steps=self.config.steps,
                random_start=self.config.random_start,
                proj_mode=proj_mode,
                renderer=renderer,
                eps_img=eps_img,
            )
            self.use_pgdwsfeat = True
        except ImportError:
            print("Warning: PGDWSFeat not available, falling back to simple WeightSpacePGD")
            self.pgd = WeightSpacePGD(
                model=model,
                eps=self.config.eps,
                steps=self.config.steps,
                alpha=self.config.alpha,
                random_start=self.config.random_start,
            )
            self.use_pgdwsfeat = False

    def forward(self, wsfeat, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with clean and adversarial predictions."""
        clean_logits = self.model(wsfeat)
        adv_wsfeat = self.pgd(wsfeat, labels)
        adv_logits = self.model(adv_wsfeat)
        return clean_logits, adv_logits

    def train_step(
        self,
        wsfeat,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> dict:
        """Single adversarial training step."""
        optimizer.zero_grad()

        clean_logits, adv_logits = self.forward(wsfeat, labels)

        clean_loss = F.cross_entropy(clean_logits, labels)
        adv_loss = F.cross_entropy(adv_logits, labels)

        lambda_adv = self.config.lambda_adv
        total_loss = (1 - lambda_adv) * clean_loss + lambda_adv * adv_loss

        total_loss.backward()
        optimizer.step()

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


def create_at_trainer(
    model: nn.Module,
    at_type: str,
    config: Optional[ATConfig] = None,
    **kwargs
) -> Union[EmbeddingSpaceAT, FullPipelineAT]:
    """
    Factory function to create adversarial training wrapper.

    Args:
        model: Base model
        at_type: Type of AT ('embedding', 'full_pipeline', 'full_pipeline_icop')
        config: AT configuration
        **kwargs: Additional arguments

    Returns:
        Adversarial training wrapper
    """
    config = config or ATConfig()

    if at_type == 'embedding':
        encoder = kwargs.get('encoder')
        classifier = kwargs.get('classifier')
        if encoder is None or classifier is None:
            raise ValueError("Embedding AT requires 'encoder' and 'classifier' kwargs")
        return EmbeddingSpaceAT(encoder, classifier, config)

    elif at_type == 'full_pipeline':
        return FullPipelineAT(
            model=model,
            config=config,
            proj_mode=kwargs.get('proj_mode', 'weight_linf'),
            renderer=kwargs.get('renderer'),
            eps_img=kwargs.get('eps_img'),
        )

    elif at_type == 'full_pipeline_icop':
        renderer = kwargs.get('renderer')
        if renderer is None:
            raise ValueError("ICOP AT requires 'renderer' kwarg")
        return FullPipelineATWithPGDWSFeat(
            model=model,
            config=config,
            renderer=renderer,
            eps_img=kwargs.get('eps_img', 0.3),
            proj_mode='icop',
        )

    else:
        raise ValueError(f"Unknown AT type: {at_type}")
