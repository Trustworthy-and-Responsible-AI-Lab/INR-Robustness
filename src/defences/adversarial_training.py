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
    # For ImageSpacePGD (finite difference gradient estimation)
    fd_eta: float = 0.01       # Finite difference step size
    num_samples: int = 1       # Number of samples for gradient estimation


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

        # Set classifier to eval mode during PGD to avoid updating BatchNorm stats
        was_training = self.classifier.training
        self.classifier.eval()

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

        # Restore training mode
        if was_training:
            self.classifier.train()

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


class SurrogateAttackModel(nn.Module):
    """
    Wrapper model for PGD attack using a surrogate.
    Maps: images -> surrogate -> INR weights -> victim -> logits

    This makes the full pipeline differentiable for standard PGD.
    """
    def __init__(self, surrogate, victim, weight_shapes, bias_shapes):
        super().__init__()
        self.surrogate = surrogate
        self.victim = victim
        self.weight_shapes = weight_shapes
        self.bias_shapes = bias_shapes

    def forward(self, imgs):
        from attacks.surrogate.train_surrogate_i2i import unflatten_to_wsfeat

        batch_size = imgs.shape[0]
        # Image -> flattened INR weights via surrogate
        flat_imgs = imgs.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)
        pred_inr_flat = self.surrogate(flat_imgs)

        # Unflatten to WeightSpaceFeatures
        wsfeat = unflatten_to_wsfeat(
            pred_inr_flat,
            self.weight_shapes,
            self.bias_shapes,
            device=imgs.device
        )

        # INR weights -> Logits via victim
        logits = self.victim(wsfeat)
        return logits


class ImageSpacePGD:
    """
    PGD attack in image space for full-pipeline adversarial training.

    Uses a trained surrogate model to make the pipeline differentiable,
    then applies standard torchattacks PGD.

    The surrogate maps: image -> INR weights (differentiable)
    Then victim classifies: INR weights -> logits
    """

    def __init__(
        self,
        model: nn.Module,
        inr_builder,
        eps: float = 0.1,
        steps: int = 10,
        alpha: Optional[float] = None,
        random_start: bool = True,
        surrogate: nn.Module = None,
        weight_shapes: list = None,
        bias_shapes: list = None,
        img_scale: list = [0, 1],
        norm: str = 'linf',
        # Legacy params (for backward compatibility)
        fd_eta: float = 0.01,
        num_samples: int = 1,
    ):
        """
        Args:
            model: Classifier model (wsfeat -> logits)
            inr_builder: BatchedINRBuilder instance for fitting INRs
            eps: Image-space L-inf perturbation bound
            steps: Number of PGD iterations
            alpha: Step size (default: 2*eps/steps)
            random_start: Random initialization in eps-ball
            surrogate: Trained surrogate model (image -> INR weights)
            weight_shapes: List of weight shapes for INR
            bias_shapes: List of bias shapes for INR
            img_scale: Image value range [min, max]
            norm: Attack norm ('linf', 'l2', 'l1')
        """
        self.model = model
        self.inr_builder = inr_builder
        self.eps = eps
        self.steps = steps
        self.alpha = alpha if alpha is not None else 2 * eps / steps
        self.random_start = random_start
        self.surrogate = surrogate
        self.weight_shapes = weight_shapes
        self.bias_shapes = bias_shapes
        self.img_scale = img_scale
        self.norm = norm

        # Create attack model and PGD attacker if surrogate is provided
        self.attack = None
        if surrogate is not None:
            self._setup_pgd_attack()

    def _setup_pgd_attack(self):
        """Setup torchattacks PGD with surrogate model."""
        from attacks.torchattacks.attacks.pgd import PGD
        from attacks.torchattacks.attacks.pgdl1 import PGDL1
        from attacks.torchattacks.attacks.pgdl2 import PGDL2

        # Create attack model wrapper
        attack_model = SurrogateAttackModel(
            self.surrogate,
            self.model,
            self.weight_shapes,
            self.bias_shapes
        )

        # Select PGD variant based on norm
        PGD_MAP = {"linf": PGD, "l2": PGDL2, "l1": PGDL1}
        pgd_cls = PGD_MAP.get(self.norm, PGD)

        self.attack = pgd_cls(
            model=attack_model,
            eps=self.eps,
            alpha=self.alpha,
            steps=self.steps,
            img_scale=self.img_scale,
            random_start=self.random_start,
        )
        self.attack_model = attack_model

    def __call__(self, images: torch.Tensor, labels: torch.Tensor):
        """Generate adversarial images and fit INRs."""
        return self.forward(images, labels)

    def forward(self, images: torch.Tensor, labels: torch.Tensor):
        """
        Generate adversarial images using torchattacks PGD.

        Args:
            images: Clean images (B, C, H, W)
            labels: True labels

        Returns:
            Tuple of (adversarial_wsfeat, adversarial_images)
        """
        from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures
        import sys

        device = images.device

        if self.attack is None:
            raise ValueError(
                "Surrogate model not provided. ImageSpacePGD requires a trained surrogate. "
                "Use train_surrogate_i2i.py to train one first."
            )

        # Set models to eval mode during attack
        was_training = self.model.training
        self.model.eval()
        self.surrogate.eval()

        # print(f"    Running PGD attack (eps={self.eps}, steps={self.steps})...", end='')
        sys.stdout.flush()

        # Run PGD attack using torchattacks
        with torch.enable_grad():
            adv_images = self.attack(images, labels)

        # print(" done")
        sys.stdout.flush()

        # Restore training mode
        if was_training:
            self.model.train()

        # Fit actual INRs for the adversarial images (for training)
        with torch.no_grad():
            wts_and_bs_final, _ = self.inr_builder.build_wts_and_bs_from_img(adv_images)
            adv_wsfeat_final = WeightSpaceFeatures(*wts_and_bs_final).to(device)

        return adv_wsfeat_final, adv_images.detach()


class FullPipelineAT(nn.Module):
    """
    Full Pipeline Adversarial Training with image-space attacks.

    Trains the classifier to be robust by:
    1. Perturbing images with PGD in image space (using surrogate for differentiability)
    2. Fitting INRs from adversarial images
    3. Training on both clean and adversarial INR weights

    Requires a trained surrogate model (I2IMLP) that maps images to INR weights.
    This makes the pipeline differentiable for standard PGD attacks.
    """

    def __init__(
        self,
        model: nn.Module,
        inr_builder,
        config: Optional[ATConfig] = None,
        surrogate: nn.Module = None,
        weight_shapes: list = None,
        bias_shapes: list = None,
        img_scale: list = [0, 1],
        norm: str = 'linf',
    ):
        """
        Args:
            model: Classifier model (wsfeat -> logits)
            inr_builder: BatchedINRBuilder instance for fitting INRs from images
            config: Adversarial training configuration
            surrogate: Trained surrogate model (image -> INR weights)
            weight_shapes: List of weight shapes for INR
            bias_shapes: List of bias shapes for INR
            img_scale: Image value range [min, max]
            norm: Attack norm ('linf', 'l2', 'l1')
        """
        super().__init__()
        self.model = model
        self.inr_builder = inr_builder
        self.config = config or ATConfig()
        self.surrogate = surrogate

        if surrogate is None:
            raise ValueError(
                "FullPipelineAT requires a trained surrogate model. "
                "Train one using train_surrogate_i2i.py first."
            )

        # Create image-space PGD attack with surrogate
        self.pgd = ImageSpacePGD(
            model=self.model,
            inr_builder=self.inr_builder,
            eps=self.config.eps,
            steps=self.config.steps,
            alpha=self.config.alpha,
            random_start=self.config.random_start,
            surrogate=surrogate,
            weight_shapes=weight_shapes,
            bias_shapes=bias_shapes,
            img_scale=img_scale,
            norm=norm,
        )

    def forward(
        self,
        images: torch.Tensor,
        wsfeat,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with clean and adversarial predictions.

        Args:
            images: Clean images (B, C, H, W)
            wsfeat: Pre-computed clean WeightSpaceFeatures
            labels: True labels

        Returns:
            (clean_logits, adv_logits, adv_images)
        """
        # Clean forward (use pre-computed wsfeat for efficiency)
        clean_logits = self.model(wsfeat)

        # Generate adversarial images and fit INRs
        adv_wsfeat, adv_images = self.pgd(images, labels)

        # Adversarial forward
        adv_logits = self.model(adv_wsfeat)

        return clean_logits, adv_logits, adv_images

    def train_step(
        self,
        images: torch.Tensor,
        wsfeat,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> dict:
        """
        Single adversarial training step.

        Args:
            images: Clean images (B, C, H, W)
            wsfeat: Pre-computed clean WeightSpaceFeatures
            labels: True labels
            optimizer: Optimizer

        Returns:
            Dictionary with loss values and metrics
        """
        optimizer.zero_grad()

        clean_logits, adv_logits, _ = self.forward(images, wsfeat, labels)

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


class HypernetSurrogateAttackModel(nn.Module):
    """
    Wrapper model for PGD attack using a hypernetwork surrogate.
    Maps: images -> hypernet -> INR weights -> victim -> logits

    This makes the full pipeline differentiable for standard PGD using a hypernet.
    """
    def __init__(self, surrogate, victim):
        """
        Args:
            surrogate: Hypernet model (ConvolutionalNeuralProcessImplicit2DHypernet)
            victim: VictimWrapper that classifies INR weights
        """
        super().__init__()
        self.surrogate = surrogate
        self.victim = victim

    def forward(self, imgs):
        from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures, state_dict_to_tensors
        from torch.utils.data import default_collate

        # Generate INR weights from images using hypernet
        inr, _ = self.surrogate.get_hypo_net_weights({'img_sparse': imgs})

        # Convert hypo_params to state dicts for individual models
        state_dicts = []
        batch_size = next(iter(inr.values())).shape[0]
        for i in range(batch_size):
            state_dict = {key: value[i] for key, value in inr.items()}
            state_dicts.append(state_dict)

        wts_and_bs = [state_dict_to_tensors(sd) for sd in state_dicts]
        wts_and_bs = default_collate(wts_and_bs)
        wsfeat = WeightSpaceFeatures(*wts_and_bs).to(imgs.device)

        # Get logits from victim model
        logits = self.victim(wsfeat)
        return logits


class ImageSpacePGD_Hypernet:
    """
    PGD attack in image space using a hypernetwork for differentiability.

    Uses a trained hypernetwork model to make the pipeline differentiable,
    then applies standard torchattacks PGD.

    The hypernetwork maps: image -> INR weights (differentiable)
    Then victim classifies: INR weights -> logits
    """

    def __init__(
        self,
        model: nn.Module,
        inr_builder,
        eps: float = 0.1,
        steps: int = 10,
        alpha: Optional[float] = None,
        random_start: bool = True,
        surrogate: nn.Module = None,
        img_scale: list = [0, 1],
        norm: str = 'linf',
    ):
        """
        Args:
            model: Classifier model (wsfeat -> logits)
            inr_builder: BatchedINRBuilder instance for fitting INRs
            eps: Image-space L-inf perturbation bound
            steps: Number of PGD iterations
            alpha: Step size (default: 2*eps/steps)
            random_start: Random initialization in eps-ball
            surrogate: Trained hypernetwork model (image -> INR weights)
            img_scale: Image value range [min, max]
            norm: Attack norm ('linf', 'l2', 'l1')
        """
        self.model = model
        self.inr_builder = inr_builder
        self.eps = eps
        self.steps = steps
        self.alpha = alpha if alpha is not None else 2 * eps / steps
        self.random_start = random_start
        self.surrogate = surrogate
        self.img_scale = img_scale
        self.norm = norm

        # Create attack model and PGD attacker if surrogate is provided
        self.attack = None
        if surrogate is not None:
            self._setup_pgd_attack()

    def _setup_pgd_attack(self):
        """Setup torchattacks PGD with hypernetwork surrogate model."""
        from attacks.torchattacks.attacks.pgd import PGD
        from attacks.torchattacks.attacks.pgdl1 import PGDL1
        from attacks.torchattacks.attacks.pgdl2 import PGDL2

        # Create attack model wrapper using hypernetwork
        attack_model = HypernetSurrogateAttackModel(
            self.surrogate,
            self.model,
        )

        # Select PGD variant based on norm
        PGD_MAP = {"linf": PGD, "l2": PGDL2, "l1": PGDL1}
        pgd_cls = PGD_MAP.get(self.norm, PGD)

        self.attack = pgd_cls(
            model=attack_model,
            eps=self.eps,
            alpha=self.alpha,
            steps=self.steps,
            img_scale=self.img_scale,
            random_start=self.random_start,
        )
        self.attack_model = attack_model

    def __call__(self, images: torch.Tensor, labels: torch.Tensor):
        """Generate adversarial images and fit INRs."""
        return self.forward(images, labels)

    def forward(self, images: torch.Tensor, labels: torch.Tensor):
        """
        Generate adversarial images using torchattacks PGD with hypernetwork.

        Args:
            images: Clean images (B, C, H, W)
            labels: True labels

        Returns:
            Tuple of (adversarial_wsfeat, adversarial_images)
        """
        from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures

        device = images.device

        if self.attack is None:
            raise ValueError(
                "Hypernetwork surrogate model not provided. ImageSpacePGD_Hypernet requires a trained hypernetwork."
            )

        # Set models to eval mode during attack
        was_training = self.model.training
        self.model.eval()
        self.surrogate.eval()

        # Run PGD attack using torchattacks
        with torch.enable_grad():
            adv_images = self.attack(images, labels)

        # Restore training mode
        if was_training:
            self.model.train()

        # Fit actual INRs for the adversarial images (for training)
        with torch.no_grad():
            wts_and_bs_final, _ = self.inr_builder.build_wts_and_bs_from_img(adv_images)
            adv_wsfeat_final = WeightSpaceFeatures(*wts_and_bs_final).to(device)

        return adv_wsfeat_final, adv_images.detach()


class FullPipelineAT_Hypernet(nn.Module):
    """
    Full Pipeline Adversarial Training using hypernetwork for differentiable attacks.

    Trains the classifier to be robust by:
    1. Using hypernetwork to generate INR weights differentiably
    2. Perturbing images with PGD in image space
    3. Fitting INRs from adversarial images
    4. Training on both clean and adversarial INR weights

    Requires a trained hypernetwork model that maps images to INR weights.
    """

    def __init__(
        self,
        model: nn.Module,
        inr_builder,
        config: Optional[ATConfig] = None,
        surrogate: nn.Module = None,
        img_scale: list = [0, 1],
        norm: str = 'linf',
    ):
        """
        Args:
            model: Classifier model (wsfeat -> logits)
            inr_builder: BatchedINRBuilder instance for fitting INRs from images
            config: Adversarial training configuration
            surrogate: Trained hypernetwork model (image -> INR weights)
            img_scale: Image value range [min, max]
            norm: Attack norm ('linf', 'l2', 'l1')
        """
        super().__init__()
        self.model = model
        self.inr_builder = inr_builder
        self.config = config or ATConfig()
        self.surrogate = surrogate

        if surrogate is None:
            raise ValueError(
                "FullPipelineAT_Hypernet requires a trained hypernetwork model. "
                "Train one using train_hypernet first."
            )

        # Create image-space PGD attack with hypernetwork
        self.pgd = ImageSpacePGD_Hypernet(
            model=self.model,
            inr_builder=self.inr_builder,
            eps=self.config.eps,
            steps=self.config.steps,
            alpha=self.config.alpha,
            random_start=self.config.random_start,
            surrogate=surrogate,
            img_scale=img_scale,
            norm=norm,
        )

    def forward(
        self,
        images: torch.Tensor,
        wsfeat,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with clean and adversarial predictions.

        Args:
            images: Clean images (B, C, H, W)
            wsfeat: Pre-computed clean WeightSpaceFeatures
            labels: True labels

        Returns:
            (clean_logits, adv_logits, adv_images)
        """
        # Clean forward (use pre-computed wsfeat for efficiency)
        clean_logits = self.model(wsfeat)

        # Generate adversarial images and fit INRs
        adv_wsfeat, adv_images = self.pgd(images, labels)

        # Adversarial forward
        adv_logits = self.model(adv_wsfeat)

        return clean_logits, adv_logits, adv_images

    def train_step(
        self,
        images: torch.Tensor,
        wsfeat,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> dict:
        """
        Single adversarial training step.

        Args:
            images: Clean images (B, C, H, W)
            wsfeat: Pre-computed clean WeightSpaceFeatures
            labels: True labels
            optimizer: Optimizer

        Returns:
            Dictionary with loss values and metrics
        """
        optimizer.zero_grad()

        clean_logits, adv_logits, _ = self.forward(images, wsfeat, labels)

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


class ImageSpacePGD_FD:
    """
    PGD attack in image space using finite difference gradient estimation.

    Uses finite differences to estimate gradients through the non-differentiable
    INR fitting process. No surrogate model required.

    Gradient estimation: ∇ℒ ≈ [ℒ(x+ηd) - ℒ(x-ηd)] / 2η
    where d is a random direction.
    """

    def __init__(
        self,
        model: nn.Module,
        inr_builder,
        eps: float = 0.1,
        steps: int = 10,
        alpha: Optional[float] = None,
        random_start: bool = True,
        img_scale: list = [0, 1],
        norm: str = 'linf',
        fd_eta: float = 0.01,
        num_samples: int = 1,
    ):
        """
        Args:
            model: Classifier model (wsfeat -> logits)
            inr_builder: BatchedINRBuilder instance for fitting INRs
            eps: Image-space L-inf perturbation bound
            steps: Number of PGD iterations
            alpha: Step size (default: 2*eps/steps)
            random_start: Random initialization in eps-ball
            img_scale: Image value range [min, max]
            norm: Attack norm ('linf', 'l2', 'l1')
            fd_eta: Finite difference step size
            num_samples: Number of random directions for gradient estimation
        """
        self.model = model
        self.inr_builder = inr_builder
        self.eps = eps
        self.steps = steps
        self.alpha = alpha if alpha is not None else 2 * eps / steps
        self.random_start = random_start
        self.img_scale = img_scale
        self.norm = norm
        self.fd_eta = fd_eta
        self.num_samples = num_samples

    def _estimate_gradient_fd(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Estimate gradient using finite differences.

        Args:
            images: Input images (B, C, H, W)
            labels: True labels

        Returns:
            Estimated gradient (B, C, H, W)
        """
        from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures

        device = images.device
        batch_size = images.shape[0]
        grad_estimate = torch.zeros_like(images)

        for _ in range(self.num_samples):
            # Random direction
            d = torch.randn_like(images)
            d = d / d.view(batch_size, -1).norm(dim=1, keepdim=True).view(batch_size, 1, 1, 1)

            # Forward difference: f(x + eta*d)
            images_plus = torch.clamp(images + self.fd_eta * d, self.img_scale[0], self.img_scale[1])
            with torch.no_grad():
                wts_and_bs_plus, _ = self.inr_builder.build_wts_and_bs_from_img(images_plus)
                wsfeat_plus = WeightSpaceFeatures(*wts_and_bs_plus).to(device)
                logits_plus = self.model(wsfeat_plus)
                loss_plus = F.cross_entropy(logits_plus, labels, reduction='none')

            # Backward difference: f(x - eta*d)
            images_minus = torch.clamp(images - self.fd_eta * d, self.img_scale[0], self.img_scale[1])
            with torch.no_grad():
                wts_and_bs_minus, _ = self.inr_builder.build_wts_and_bs_from_img(images_minus)
                wsfeat_minus = WeightSpaceFeatures(*wts_and_bs_minus).to(device)
                logits_minus = self.model(wsfeat_minus)
                loss_minus = F.cross_entropy(logits_minus, labels, reduction='none')

            # Finite difference gradient estimate
            grad_d = (loss_plus - loss_minus) / (2 * self.fd_eta)
            grad_estimate += grad_d.view(batch_size, 1, 1, 1) * d

        grad_estimate /= self.num_samples
        return grad_estimate

    def __call__(self, images: torch.Tensor, labels: torch.Tensor):
        """Generate adversarial images and fit INRs."""
        return self.forward(images, labels)

    def forward(self, images: torch.Tensor, labels: torch.Tensor):
        """
        Generate adversarial images using PGD with finite difference gradients.

        Args:
            images: Clean images (B, C, H, W)
            labels: True labels

        Returns:
            Tuple of (adversarial_wsfeat, adversarial_images)
        """
        from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures

        device = images.device

        # Set model to eval mode during attack
        was_training = self.model.training
        self.model.eval()

        # Clone for perturbation
        adv_images = images.clone().detach()

        # Random start
        if self.random_start:
            adv_images = adv_images + torch.empty_like(adv_images).uniform_(-self.eps, self.eps)
            adv_images = torch.clamp(adv_images, self.img_scale[0], self.img_scale[1])

        # PGD iterations
        for _ in range(self.steps):
            # Estimate gradient using finite differences
            grad = self._estimate_gradient_fd(adv_images, labels)

            # PGD step (maximize loss)
            adv_images = adv_images + self.alpha * grad.sign()

            # Project back to eps-ball
            delta = torch.clamp(adv_images - images, -self.eps, self.eps)
            adv_images = torch.clamp(images + delta, self.img_scale[0], self.img_scale[1])

        # Restore training mode
        if was_training:
            self.model.train()

        # Fit actual INRs for the adversarial images
        with torch.no_grad():
            wts_and_bs_final, _ = self.inr_builder.build_wts_and_bs_from_img(adv_images)
            adv_wsfeat_final = WeightSpaceFeatures(*wts_and_bs_final).to(device)

        return adv_wsfeat_final, adv_images.detach()


class FullPipelineAT_FD(nn.Module):
    """
    Full Pipeline Adversarial Training using finite difference gradient estimation.

    Trains the classifier to be robust by:
    1. Using finite differences to estimate gradients through INR fitting
    2. Perturbing images with PGD in image space
    3. Fitting INRs from adversarial images
    4. Training on both clean and adversarial INR weights

    No surrogate model required - uses finite differences for gradient estimation.
    """

    def __init__(
        self,
        model: nn.Module,
        inr_builder,
        config: Optional[ATConfig] = None,
        img_scale: list = [0, 1],
        norm: str = 'linf',
    ):
        """
        Args:
            model: Classifier model (wsfeat -> logits)
            inr_builder: BatchedINRBuilder instance for fitting INRs from images
            config: Adversarial training configuration
            img_scale: Image value range [min, max]
            norm: Attack norm ('linf', 'l2', 'l1')
        """
        super().__init__()
        self.model = model
        self.inr_builder = inr_builder
        self.config = config or ATConfig()

        # Create image-space PGD attack with finite differences
        self.pgd = ImageSpacePGD_FD(
            model=self.model,
            inr_builder=self.inr_builder,
            eps=self.config.eps,
            steps=self.config.steps,
            alpha=self.config.alpha,
            random_start=self.config.random_start,
            img_scale=img_scale,
            norm=norm,
            fd_eta=self.config.fd_eta,
            num_samples=self.config.num_samples,
        )

    def forward(
        self,
        images: torch.Tensor,
        wsfeat,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with clean and adversarial predictions.

        Args:
            images: Clean images (B, C, H, W)
            wsfeat: Pre-computed clean WeightSpaceFeatures
            labels: True labels

        Returns:
            (clean_logits, adv_logits, adv_images)
        """
        # Clean forward (use pre-computed wsfeat for efficiency)
        clean_logits = self.model(wsfeat)

        # Generate adversarial images and fit INRs
        adv_wsfeat, adv_images = self.pgd(images, labels)

        # Adversarial forward
        adv_logits = self.model(adv_wsfeat)

        return clean_logits, adv_logits, adv_images

    def train_step(
        self,
        images: torch.Tensor,
        wsfeat,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> dict:
        """
        Single adversarial training step.

        Args:
            images: Clean images (B, C, H, W)
            wsfeat: Pre-computed clean WeightSpaceFeatures
            labels: True labels
            optimizer: Optimizer

        Returns:
            Dictionary with loss values and metrics
        """
        optimizer.zero_grad()

        clean_logits, adv_logits, _ = self.forward(images, wsfeat, labels)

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


def create_at_trainer(
    model: nn.Module,
    at_type: str,
    config: Optional[ATConfig] = None,
    **kwargs
) -> Union[EmbeddingSpaceAT, FullPipelineAT, FullPipelineAT_Hypernet, FullPipelineAT_FD]:
    """
    Factory function to create adversarial training wrapper.

    Args:
        model: Base model
        at_type: Type of AT ('embedding', 'full_pipeline', 'full_pipeline_hypernet', 'full_pipeline_fd')
        config: AT configuration
        **kwargs: Additional arguments:
            - encoder: Required for 'embedding' AT
            - classifier: Required for 'embedding' AT
            - inr_builder: Required for 'full_pipeline*' AT
            - surrogate: Required for 'full_pipeline' and 'full_pipeline_hypernet'
            - weight_shapes, bias_shapes: Required for 'full_pipeline'
            - img_scale: Image value range (default: [0, 1])
            - norm: Attack norm (default: 'linf')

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
        inr_builder = kwargs.get('inr_builder')
        surrogate = kwargs.get('surrogate')
        weight_shapes = kwargs.get('weight_shapes')
        bias_shapes = kwargs.get('bias_shapes')
        img_scale = kwargs.get('img_scale', [0, 1])
        norm = kwargs.get('norm', 'linf')
        if inr_builder is None:
            raise ValueError("Full pipeline AT requires 'inr_builder' kwarg (BatchedINRBuilder)")
        if surrogate is None:
            raise ValueError("Full pipeline AT requires 'surrogate' kwarg (trained MLP surrogate)")
        return FullPipelineAT(
            model=model,
            inr_builder=inr_builder,
            config=config,
            surrogate=surrogate,
            weight_shapes=weight_shapes,
            bias_shapes=bias_shapes,
            img_scale=img_scale,
            norm=norm,
        )

    elif at_type == 'full_pipeline_hypernet':
        inr_builder = kwargs.get('inr_builder')
        surrogate = kwargs.get('surrogate')
        img_scale = kwargs.get('img_scale', [0, 1])
        norm = kwargs.get('norm', 'linf')
        if inr_builder is None:
            raise ValueError("Full pipeline hypernet AT requires 'inr_builder' kwarg")
        if surrogate is None:
            raise ValueError("Full pipeline hypernet AT requires 'surrogate' kwarg (trained hypernetwork)")
        return FullPipelineAT_Hypernet(
            model=model,
            inr_builder=inr_builder,
            config=config,
            surrogate=surrogate,
            img_scale=img_scale,
            norm=norm,
        )

    elif at_type == 'full_pipeline_fd':
        inr_builder = kwargs.get('inr_builder')
        img_scale = kwargs.get('img_scale', [0, 1])
        norm = kwargs.get('norm', 'linf')
        if inr_builder is None:
            raise ValueError("Full pipeline FD AT requires 'inr_builder' kwarg")
        return FullPipelineAT_FD(
            model=model,
            inr_builder=inr_builder,
            config=config,
            img_scale=img_scale,
            norm=norm,
        )

    else:
        raise ValueError(f"Unknown AT type: {at_type}. Supported: 'embedding', 'full_pipeline', 'full_pipeline_hypernet', 'full_pipeline_fd'")
