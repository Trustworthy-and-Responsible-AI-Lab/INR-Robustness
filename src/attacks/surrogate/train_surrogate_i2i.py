import os
import time
import argparse
from typing import Any, Optional
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.autograd.forward_ad as fwAD
from matplotlib import pyplot as plt
from omegaconf import OmegaConf
from basemodels.utils.nfn.nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures, state_dict_to_tensors
from basemodels.inr2array import AutoEncoder, PerceiverPooling
from functools import partial
from basemodels.utils.nfn.data_utils import SirenAndOriginalDataset
from basemodels.nft import TransformerClassifier
from attacks.utils import BatchedINRBuilder
from ..gaussian_perturb.make_gaussian_perturbed_samples import assert_within_eps
from torch.amp import autocast
from utils.wandb_manager import WandbManager
from utils.path_config import PathConfig
from .cnn_surrogates import I2ICNNWrapper, create_cnn_surrogate
from ..hypernet.train_hypernet.loss_functions import CurriculumClsWeight


# =============================================================================
# Layer Freezing Utilities for Cls Phase Stabilization
# =============================================================================

def freeze_surrogate_backbone(surrogate, surrogate_type='cnn'):
    """
    Freeze backbone layers of surrogate, keeping head trainable.

    This prevents cls gradients from destabilizing the learned INR reconstruction,
    while still allowing the model to adapt for classification.

    Args:
        surrogate: The surrogate model (I2ICNNWrapper, I2IMLP, etc.)
        surrogate_type: 'cnn' for CNN-based, 'mlp' for MLP-based surrogates

    Returns:
        Number of trainable parameters after freezing
    """
    if surrogate_type == 'cnn' or hasattr(surrogate, 'cnn'):
        # CNN surrogate: freeze backbone, keep head trainable
        # I2ICNNWrapper -> self.cnn (I2ICNN) -> self.backbone + self.head
        cnn = surrogate.cnn if hasattr(surrogate, 'cnn') else surrogate

        # Freeze backbone
        for param in cnn.backbone.parameters():
            param.requires_grad = False

        # Keep head trainable
        for param in cnn.head.parameters():
            param.requires_grad = True

        print(f"[Freeze] CNN backbone frozen. Head remains trainable.")

    else:
        # MLP surrogate: freeze all but last N layers
        # I2IMLP has self.net = Sequential(Linear, ReLU, ..., Linear)
        # Keep last 2 modules trainable (final Linear layer)
        modules = list(surrogate.net.children())
        n_keep_trainable = 2  # Last Linear + potentially preceding ReLU

        for i, module in enumerate(modules):
            if i < len(modules) - n_keep_trainable:
                for param in module.parameters():
                    param.requires_grad = False
            else:
                for param in module.parameters():
                    param.requires_grad = True

        print(f"[Freeze] MLP layers frozen except last {n_keep_trainable} modules.")

    trainable_params = sum(p.numel() for p in surrogate.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in surrogate.parameters())
    print(f"[Freeze] Trainable: {trainable_params:,} / {total_params:,} "
          f"({100*trainable_params/total_params:.1f}%)")

    return trainable_params


def get_v(x):
    '''Generates random tensor of x.shape with elements in the range [-1, 1].'''
    return torch.rand(x.shape, device=x.device) * 2 - 1


class I2IMLP(nn.Module):
    """Simple MLP surrogate: Image -> INR weights (flattened)."""
    def __init__(self, in_features, out_features, hidden_features=512, hidden_layers=3):
        super().__init__()
        self.net = []
        self.net.append(nn.Linear(in_features, hidden_features))
        self.net.append(nn.ReLU())
        for i in range(hidden_layers):
            self.net.append(nn.Linear(hidden_features, hidden_features))
            self.net.append(nn.ReLU())
        self.net.append(nn.Linear(hidden_features, out_features))
        self.net = nn.Sequential(*self.net)

    def forward(self, x):
        return self.net(x)


def get_inr_param_count_from_shapes(weight_shapes, bias_shapes) -> int:
    """
    Calculate total parameter count from weight and bias shapes.

    Args:
        weight_shapes: List of tuples with shapes (excluding batch dim)
        bias_shapes: List of tuples with shapes (excluding batch dim)
    """
    total = 0
    for shape in weight_shapes:
        total += np.prod(shape)
    for shape in bias_shapes:
        total += np.prod(shape)
    return int(total)


def flatten_wsfeat(wsfeat: WeightSpaceFeatures) -> torch.Tensor:
    """Flatten WeightSpaceFeatures to (batch, total_params) tensor."""
    batch_size = wsfeat.weights[0].shape[0]
    parts = []
    for w in wsfeat.weights:
        parts.append(w.reshape(batch_size, -1))
    for b in wsfeat.biases:
        parts.append(b.reshape(batch_size, -1))
    return torch.cat(parts, dim=1)


def unflatten_to_wsfeat(flat: torch.Tensor, weight_shapes, bias_shapes, device='cuda') -> WeightSpaceFeatures:
    """
    Unflatten (batch, total_params) tensor back to WeightSpaceFeatures.

    Args:
        flat: (batch, total_params) tensor
        weight_shapes: List of shape tuples (excluding batch), e.g., [(1, 32, 2), (1, 32, 32), ...]
        bias_shapes: List of shape tuples (excluding batch), e.g., [(1, 32), (1, 32), ...]
    """
    batch_size = flat.shape[0]
    weights = []
    biases = []
    offset = 0

    for shape in weight_shapes:
        numel = int(np.prod(shape))
        w = flat[:, offset:offset + numel].reshape(batch_size, *shape)
        weights.append(w)
        offset += numel

    for shape in bias_shapes:
        numel = int(np.prod(shape))
        b = flat[:, offset:offset + numel].reshape(batch_size, *shape)
        biases.append(b)
        offset += numel

    return WeightSpaceFeatures(tuple(weights), tuple(biases)).to(device)


def perturb_weight(weight, alpha=0.001):
    """Perturb weight with uniform noise in [-alpha, alpha]."""
    noise = 2 * alpha * torch.rand_like(weight) - alpha
    return weight + noise


def step(batch,
         celoss,
         surrogate,
         victim,  # INR -> embedding (NFT encoder) or None for NFN
         builder,
         alpha,
         lam_inr,
         lam_der,
         lam_cls,
         lam_recon,
         weight_shapes,
         bias_shapes,
         if_FD=False,
         adv_fd=False,
         device='cuda',
         amp_enabled=False):
    """
    One training/eval step for i2i-fd surrogate.

    Loss = lam_inr * ||pred_inr - target_inr||^2
         + lam_der * ||d_pred/d_x - d_target/d_x||^2  (FD only)
         + lam_cls * CrossEntropy(clf(embed(pred_inr)), label)

    Args:
        amp_enabled: If True, use mixed precision for main computation.
                     loss_der is always computed in float32 for numerical stability.
    """
    inrs, imgs, labels = batch
    device = torch.device("cuda")
    labels = labels.to(device)
    imgs = imgs.to(device)  # (B, C, H, W) in [-1, 1]
    inrs = tuple([[i.to(device) for i in inr] for inr in inrs])
    batch_size = labels.shape[0]

    # Get target INR weights as flat vector
    target_wsfeat = WeightSpaceFeatures(*inrs).to(device)
    flat_target_inr = flatten_wsfeat(target_wsfeat)  # (B, total_params)

    # Determine if using CNN or MLP surrogate
    is_cnn_surrogate = hasattr(surrogate, 'cnn')

    # Always compute flat_x for compatibility (MLP needs it, CNN wrapper expects it)
    flat_x = imgs.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)

    # =================================================================
    # Main forward pass with optional AMP
    # =================================================================
    with torch.amp.autocast('cuda', enabled=amp_enabled):
        # Surrogate prediction: Image -> INR weights
        pred_inr_flat = surrogate(flat_x)  # (B, total_params)

        # INR reconstruction loss
        loss_inr = torch.nn.functional.mse_loss(pred_inr_flat, flat_target_inr)

        # Classification loss through NFT/NFN pipeline
        pred_wsfeat = unflatten_to_wsfeat(pred_inr_flat, weight_shapes, bias_shapes, device)
        y_pred = victim(pred_wsfeat)
        loss_cls = celoss(y_pred, labels)
        acc = (y_pred.argmax(dim=1) == labels).float().mean()

        # Image reconstruction loss
        pred_imgs = builder.build_img_from_wts_and_bs(pred_wsfeat, if_wsfeat=True, requires_grad=True)
        pred_imgs = pred_imgs.permute(0, 3, 1, 2) * 2.0 - 1.0  # [-1, 1] range
        loss_img_recon = torch.nn.functional.mse_loss(pred_imgs, imgs)
        # loss_img_recon = torch.tensor(0.0, device=device)
        loss = lam_inr * loss_inr + lam_cls * loss_cls + lam_recon * loss_img_recon

    # =================================================================
    # Derivative loss (always in float32 for numerical precision)
    # Forward-mode AD doesn't work well with AMP
    # =================================================================
    loss_der = torch.tensor(0.0, device=device)

    if if_FD:
        # Ensure float32 for derivative computation
        with torch.amp.autocast('cuda', enabled=False):
            flat_x_f32 = flat_x.float()
            flat_target_inr_f32 = flat_target_inr.float()

            if adv_fd: 
                params_to_perturb = []
                for w in target_wsfeat.weights:
                    w_ = w.detach().requires_grad_(True)
                    params_to_perturb.append(w_)
                for w in target_wsfeat.biases:
                    w_ = w.detach().requires_grad_(True)
                    params_to_perturb.append(w_)
                
                flat_inr_grad_src = flat_target_inr_f32.detach().requires_grad_(True)
                
                tmp_wsfeat = unflatten_to_wsfeat(flat_inr_grad_src, weight_shapes, bias_shapes, device)
                
                tmp_pred = victim(tmp_wsfeat)
                tmp_loss = celoss(tmp_pred, labels)
                
                grads = torch.autograd.grad(tmp_loss, flat_inr_grad_src, create_graph=False)[0]
                
                grad_norms = torch.norm(grads, p=2, dim=1, keepdim=True)
                
                perturb_direction = grads / (grad_norms + 1e-8)
                
                zero_grad_mask = (grad_norms < 1e-8).squeeze()
                if zero_grad_mask.any():
                    random_dir = torch.randn_like(grads[zero_grad_mask])
                    random_dir = torch.nn.functional.normalize(random_dir, p=2, dim=1)
                    perturb_direction[zero_grad_mask] = random_dir

                flat_perturbed_inr = flat_target_inr_f32 + alpha * perturb_direction
                
                perturbed_wsfeat = unflatten_to_wsfeat(flat_perturbed_inr, weight_shapes, bias_shapes, device)
                # -------------------------------------------------------------------------

            # # Weight-space perturbation for finite difference
            else:
                perturbed_wsfeat = target_wsfeat.map(lambda w: perturb_weight(w.float(), alpha=alpha))
                perturbed_wsfeat = perturbed_wsfeat.to(device)
                flat_perturbed_inr = flatten_wsfeat(perturbed_wsfeat)

            with torch.no_grad():
                # Render perturbed INR to image
                perturbed_imgs_recon = builder.build_img_from_wts_and_bs(
                    (perturbed_wsfeat.weights, perturbed_wsfeat.biases)
                )
                x_p = torch.permute(perturbed_imgs_recon, (0, 3, 1, 2)).to(device) * 2.0 - 1.0

            # Finite difference targets
            delta_x = ((x_p - imgs.float()) / alpha).detach()  # (B, C, H, W)
            delta_inr = ((flat_perturbed_inr - flat_target_inr_f32) / alpha).detach()  # (B, total_params)

            # Forward-mode AD to compute Jacobian-vector product
            with fwAD.dual_level():
                flat_delta_x = delta_x.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)
                dual_input = fwAD.make_dual(flat_x_f32, flat_delta_x)
                _, d_hat = fwAD.unpack_dual(surrogate(dual_input))  # (B, total_params)

            loss_der = (d_hat - delta_inr).pow(2).mean()
            loss = loss + lam_der * loss_der

    metrics = {
        "loss/total": float(loss.item()),
        "loss/inr": float(loss_inr.item()),
        "loss/cls": float(loss_cls.item()),
        "loss/der": float(loss_der.item()) if if_FD else 0.0,
        "loss/recon": float(loss_img_recon.item()),
        "acc/batch": float(acc.item()),
    }

    return loss, metrics


def train_surrogate(trainloader,
                    valloader,
                    base_path,
                    surrogate,
                    victim,
                    builder: BatchedINRBuilder,
                    weight_shapes,
                    bias_shapes,
                    epochs=100,
                    alpha=0.6/7,
                    lr=5e-4,
                    lam_der=1.0,
                    lam_inr=1.0,
                    lam_cls=1.0,
                    cls_scheduler: CurriculumClsWeight = None,
                    lam_recon=1.0,
                    log_image_interval=100,
                    plot_path=None,
                    type='FD',
                    adv_fd=False,
                    # victim_model='nft',
                    device='cuda',
                    wandb_manager: Optional[WandbManager] = None,
                    patience: int = 10,
                    # =================================================================
                    # Cls Phase Stabilization Parameters (to prevent gradient explosion)
                    # =================================================================
                    grad_clip_max_norm: float = 1.0,       # Gradient clipping threshold
                    freeze_backbone_on_cls: bool = False,   # Freeze backbone when cls kicks in
                    cls_phase_lr: Optional[float] = None,  # Separate lr for cls phase (None = use lr)
                    surrogate_arch: str = 'cnn',           # 'cnn' or 'mlp' for freezing logic
                    use_amp: bool = False,                 # Enable mixed precision training
                    ):
    """
    Train I2I surrogate with curriculum learning and stability controls.

    Cls Phase Stabilization:
        When cls_loss kicks in (after delay_steps), training can become unstable
        due to conflicting gradients between loss_der and loss_cls. To prevent this:

        1. grad_clip_max_norm: Clips gradient norm to prevent explosion (default: 1.0)
        2. freeze_backbone_on_cls: Freezes backbone layers, only trains head
           - Preserves learned INR reconstruction (loss_inr, loss_der)
           - Allows head to adapt for classification
        3. cls_phase_lr: Optional lower learning rate for cls phase

    Mixed Precision (use_amp):
        When enabled, main forward pass uses float16 for ~1.5-2x speedup.
        loss_der computation always uses float32 for numerical stability.
    """
    opt = torch.optim.AdamW(surrogate.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    celoss = nn.CrossEntropyLoss()
    global_step = 0
    best_val_accuracy = 0.0
    best_val_loss = float('inf')
    best_val_cls_loss = float('inf')
    epochs_without_improvement = 0
    cls_phase_started = False  # Track if we've entered cls phase

    # GradScaler for mixed precision training
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    if use_amp:
        print(f"[AMP] Mixed precision training enabled. loss_der computed in float32.")

    surrogate.train()

    for epoch in range(epochs):
        epoch_loss = 0
        for b_idx, batch in enumerate(trainloader):
            # Get current cls_weight from curriculum scheduler
            current_lam_cls = cls_scheduler.get_weight()

            # Forward pass (AMP handled inside step function)
            loss, metrics = step(
                batch=batch,
                celoss=celoss,
                surrogate=surrogate,
                victim=victim,
                builder=builder,
                alpha=alpha,
                lam_inr=lam_inr,
                lam_der=lam_der,
                lam_cls=current_lam_cls,
                lam_recon=lam_recon,
                weight_shapes=weight_shapes,
                bias_shapes=bias_shapes,
                if_FD=type == 'FD',
                adv_fd=adv_fd,
                device=device,
                amp_enabled=use_amp,
            )

            if loss.item() != loss.item():  # NaN check
                raise ValueError(f"NaN loss encountered during train i2i-{type}.")

            # =================================================================
            # Cls Phase Transition: Freeze backbone & reinitialize optimizer
            # This happens once, at the exact step when cls_loss becomes active
            # =================================================================
            if not cls_phase_started and cls_scheduler.current_step >= cls_scheduler.delay_steps:
                cls_phase_started = True
                print(f"\n{'='*60}")
                print(f"[Cls Phase] Classification loss now active (step {cls_scheduler.current_step})")

                if freeze_backbone_on_cls:
                    # Freeze backbone to preserve learned INR reconstruction
                    freeze_surrogate_backbone(surrogate, surrogate_type=surrogate_arch)

                    # Reinitialize optimizer with only trainable parameters
                    effective_lr = cls_phase_lr if cls_phase_lr is not None else lr
                    opt = torch.optim.AdamW(
                        filter(lambda p: p.requires_grad, surrogate.parameters()),
                        lr=effective_lr,
                        weight_decay=0.01,
                        betas=(0.9, 0.999),
                        eps=1e-8
                    )
                    print(f"[Cls Phase] Optimizer reinitialized with lr={effective_lr}")

                print(f"[Cls Phase] Gradient clipping enabled: max_norm={grad_clip_max_norm}")
                print(f"{'='*60}\n")

            opt.zero_grad(set_to_none=True)

            # Backward pass with optional AMP scaling
            scaler.scale(loss).backward()

            # Unscale gradients before clipping (required for correct gradient clipping with AMP)
            scaler.unscale_(opt)

            # Gradient clipping to prevent explosion (especially important in cls phase)
            grad_norm = torch.nn.utils.clip_grad_norm_(surrogate.parameters(), max_norm=grad_clip_max_norm)

            # Optimizer step with scaler (handles inf/nan gradients gracefully)
            scaler.step(opt)
            scaler.update()

            # Step the curriculum scheduler
            cls_scheduler.step()

            # wandb scalars
            log_dict = dict(metrics)
            log_dict["fd/alpha"] = float(alpha) if type == 'FD' else None
            log_dict["curriculum/cls_weight"] = current_lam_cls
            log_dict["grad_norm"] = float(grad_norm)  # Track gradient norm for debugging

            epoch_loss += float(loss.item())
            batch_loss = float(loss.item())
            
            if wandb_manager:
                wandb_manager.log(log_dict, step=global_step)
            else:
                print(
                    f"Batch Loss: total={batch_loss:.4f} | inr={metrics['loss/inr']:.4f} | "
                    f"cls={metrics['loss/cls']:.4f} | recon={metrics['loss/recon']:.4f} | "
                    f"acc={metrics['acc/batch']:.4f}",
                    f"| der={metrics['loss/der']:.4f} " if type == 'FD' else "",
                    flush=True
                )

            global_step += 1

            if log_image_interval > 0 and (global_step % log_image_interval == 0):
                # Log some reconstructed images
                surrogate.eval()
                with torch.no_grad():
                    inrs = tuple([[i.to(device) for i in inr] for inr in batch[0]])
                    target_wsfeat = WeightSpaceFeatures(*inrs).to(device)
                    # flat_target_inr = flatten_wsfeat(target_wsfeat)  # (B, total_params)
                    flat_x = batch[1].permute(0, 2, 3, 1).contiguous().view(batch[1].shape[0], -1).to(device)
                    flat_pred_inr = surrogate(flat_x)
                    pred_wsfeat = unflatten_to_wsfeat(flat_pred_inr, weight_shapes, bias_shapes, device)

                    clean_recon = builder.build_img_from_wts_and_bs(target_wsfeat, if_wsfeat=True)
                    adv_recon = builder.build_img_from_wts_and_bs(pred_wsfeat, if_wsfeat=True)
                    
                    fig, axes = plt.subplots(4, 2, figsize=(12, 12))
                    for j in range(4):
                        clean_recon_img = clean_recon[j].detach().cpu().numpy()
                        adv_recon_img = adv_recon[j].detach().cpu().numpy()

                        axes[j, 0].imshow(clean_recon_img)
                        axes[j, 0].set_title("Clean INR Recon")
                        axes[j, 0].axis("off")

                        axes[j, 1].imshow(adv_recon_img)
                        axes[j, 1].set_title("Adv INR Recon")
                        axes[j, 1].axis("off")

                    plt.tight_layout()
                    # exp_plot_path = kwargs.get("exp_plot_path", ".")
                    os.makedirs(plot_path, exist_ok=True)
                    plt.savefig(os.path.join(plot_path, f"train_i2i_attack_{global_step}.png"))
                    if wandb_manager and wandb_manager.is_active:
                        wandb_manager.log_image("images", plt)
                    plt.close(fig)

                
        print(f"Epoch {epoch} Loss: {epoch_loss:.4f}", flush=True)

        val_accuracy, val_loss, val_cls_loss = evaluate_surrogate(
            testloader=valloader,
            surrogate=surrogate,
            victim=victim,
            builder=builder,
            weight_shapes=weight_shapes,
            bias_shapes=bias_shapes,
            alpha=alpha,
            lam_der=lam_der,
            lam_inr=lam_inr,
            lam_cls=current_lam_cls,
            lam_recon=lam_recon,
            type=type,
            # victim_model=victim_model,
            device=device
        )
        if wandb_manager:
            wandb_manager.log({
                "val/accuracy": val_accuracy,
                "val/loss": val_loss,
                "val/cls_loss": val_cls_loss,
            }, step=global_step)

        if val_cls_loss < best_val_cls_loss:
            print(
                f"Best val cls loss updated at epoch {epoch}: "
                f"{best_val_cls_loss:.4f} -> {val_cls_loss:.4f} | loss={val_loss:.4f}",
                flush=True
            )
            best_val_cls_loss = val_cls_loss
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(surrogate.state_dict(), os.path.join(base_path, "best_surrogate.pt"))
        else:
            if cls_scheduler.current_step > cls_scheduler.delay_steps:  # then start early stopping
                epochs_without_improvement += 1
                print(f"No improvement for {epochs_without_improvement} epoch(s) (patience={patience})", flush=True)
                if epochs_without_improvement >= patience:
                    print(f"Early stopping triggered at epoch {epoch}. Best val cls loss: {best_val_cls_loss:.4f}", flush=True)
                    break

    surrogate.load_state_dict(torch.load(os.path.join(base_path, "best_surrogate.pt"), weights_only=False))
    return best_val_accuracy, best_val_loss, surrogate


def evaluate_surrogate(testloader, surrogate, victim, builder, weight_shapes, bias_shapes,
                       alpha, lam_inr=1.0, lam_der=1.0, lam_cls=1.0, lam_recon=1.0, type='FD', adv_fd=False,
                    #    victim_model='nft',
                         device='cuda'):
    """Evaluate by reusing step() in no-grad mode and averaging metrics."""
    surrogate.eval()
    celoss = nn.CrossEntropyLoss()
    total_loss, total_acc, total_inr_loss, total_der_loss, total_cls_loss, total_recon_loss, n_batches = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0 
    with torch.no_grad():
        for batch in testloader:
            # Disable autocast - forward-mode AD doesn't work with AMP
            loss, metrics = step(
                batch=batch,
                celoss=celoss,
                surrogate=surrogate,
                victim=victim,
                builder=builder,
                alpha=alpha,
                lam_inr=lam_inr,
                lam_der=lam_der,
                lam_cls=lam_cls,
                lam_recon=lam_recon,
                weight_shapes=weight_shapes,
                bias_shapes=bias_shapes,
                if_FD=type == 'FD',
                adv_fd=adv_fd,
                # victim_model=victim_model,
                device=device
            )
            total_loss += float(metrics["loss/total"])
            total_acc += float(metrics["acc/batch"])
            total_inr_loss += float(metrics["loss/inr"])
            total_der_loss += float(metrics["loss/der"])
            total_cls_loss += float(metrics["loss/cls"])
            total_recon_loss += float(metrics["loss/recon"])
            n_batches += 1
    n_batches = max(n_batches, 1)
    print(
        f"Test Loss: total={total_loss/n_batches:.4f} | inr={total_inr_loss/n_batches:.4f} | "
        f"der={total_der_loss/n_batches:.4f} | cls={total_cls_loss/n_batches:.4f} | recon={total_recon_loss/n_batches:.4f}",
        flush=True
    )
    print(f"Test Accuracy: {total_acc/n_batches:.4f}", flush=True)
    surrogate.train()
    return total_acc / n_batches, total_loss / n_batches, total_cls_loss / n_batches


def main(dataset_name=None,
         type=None,
         surrogate=None,
         victim=None,
         builder=None,
         alpha=0.6/7,
         lr=5e-4,
         lam_der=1.0,
         lam_inr=1.0,
         lam_cls=1.0,
         lam_recon=1.0,
         adv_fd=False,
         wandb_project=None,
         device='cuda',
         exp_ckpt_path=None,
         epochs=100,
         patience=5,
         wandb_manager: Optional[WandbManager] = None,
         base_path=None,
         **kwargs,
         ):
    # if type == 'Naive':
    #     raise NotImplementedError("Naive i2i surrogate need to be fixed.")
    
    # Extract optional INR config from kwargs
    siren_path = kwargs.pop("siren_path", None)
    inr_config = kwargs.pop("inr_config", None)
    inr_hidden_layers = kwargs.pop("inr_hidden_layers", 1)
    inr_hidden_features = kwargs.pop("inr_hidden_features", 32)
    inr_first_omega_0 = kwargs.pop("inr_first_omega_0", 30.0)
    exp_ckpt_path = exp_ckpt_path or kwargs.get('exp_ckpt_path', None)

    # base_path = path_config.get_basemodel_dir(model=victim_model, dataset=dataset_name, inr_config=inr_config)

    # eps = 0.3 if dataset_name == "mnist" else 0.03
    # eps_scaled = eps * 2
    # alpha = eps_scaled / 20 if alpha is None else alpha

    # Determine siren_path (use provided or default)
    if siren_path is None:
        path_config = PathConfig(base_path=base_path)
        siren_path = path_config.get_siren_dir(dataset=dataset_name, inr_config=inr_config)
    print(f"Using SIREN path: {siren_path}")
    print(f"INR architecture: depth={inr_hidden_layers}, width={inr_hidden_features}, scale={inr_first_omega_0}")

    # Dataset configuration
    data_path = os.path.join(base_path, "raw")
    siren_prefix = "randinit_smaller"
    # Split points for train/val/test (default values)
    split_points = {"mnist": [55000, 60000], "fashion": [55000, 60000], "cifar": [45000, 50000]}
    dataset_split_points = split_points.get(dataset_name, [55000, 60000])

    trainset = SirenAndOriginalDataset(
        siren_path=siren_path,
        siren_prefix=siren_prefix,
        data_path=data_path,
        split="train",
        split_points=dataset_split_points,
    )
    valset = SirenAndOriginalDataset(
        siren_path=siren_path,
        siren_prefix=siren_prefix,
        data_path=data_path,
        split="val",
        split_points=dataset_split_points,
    )
    testset = SirenAndOriginalDataset(
        siren_path=siren_path,
        siren_prefix=siren_prefix,
        data_path=data_path,
        split="test",
        split_points=dataset_split_points,
    )
    trainloader = DataLoader(trainset, batch_size=kwargs.pop("batch_size", 256), shuffle=True, num_workers=4, drop_last=False)
    valloader = DataLoader(valset, batch_size=kwargs.pop("batch_size", 256), shuffle=False, num_workers=4, drop_last=False)
    testloader = DataLoader(testset, batch_size=kwargs.pop("batch_size", 256), shuffle=False, num_workers=4, drop_last=False)

    sample_batch = next(iter(trainloader))
    sample_wsfeat = WeightSpaceFeatures(*sample_batch[0]).to("cpu")
    weight_shapes = [tuple(w.shape[1:]) for w in sample_wsfeat.weights]
    bias_shapes = [tuple(b.shape[1:]) for b in sample_wsfeat.biases]
    total_params = get_inr_param_count_from_shapes(weight_shapes, bias_shapes)
    print(f"Weight shapes: {weight_shapes}")
    print(f"Bias shapes: {bias_shapes}")
    print(f"Total INR params per sample: {total_params}")

    if victim is None:
        raise ValueError("victim must be provided. Load victim model in run_attacks.py and pass it here.")
    victim.eval()

    c_out = 3 if dataset_name == "cifar" else 1
    size = 32 if dataset_name == "cifar" else 28

    surrogate_arch = kwargs.pop("surrogate_arch", 'mlp')
    # Create surrogate based on architecture choice
    if surrogate_arch == 'mlp':
        surrogate = I2IMLP(
            in_features=c_out * size * size,
            out_features=total_params,
            hidden_features=512,
            hidden_layers=3,
        ).cuda()
    elif surrogate_arch.startswith('cnn_'):
        # CNN-based surrogates (>15M params)
        cnn_type = surrogate_arch.replace('cnn_', '')  # 'resnet', 'vgg', 'unet'
        surrogate = I2ICNNWrapper(
            in_features=c_out * size * size,
            out_features=total_params,
            image_size=size,
            in_channels=c_out,
            surrogate_type=cnn_type,
        ).cuda()
    else:
        raise ValueError(f"Unknown surrogate_arch: {surrogate_arch}. "
                        f"Choose from 'mlp', 'cnn_resnet', 'cnn_vgg', 'cnn_unet'")

    print(f"Surrogate architecture: {surrogate_arch} train with adv_fd = {adv_fd}")
    print(f"Surrogate model parameters: {sum(p.numel() for p in surrogate.parameters()) / 1e6:.2f}M")
    
    if not os.path.exists(exp_ckpt_path):
        os.makedirs(exp_ckpt_path)

    if os.path.exists(os.path.join(exp_ckpt_path, "best_surrogate.pt")):
        surrogate.load_state_dict(torch.load(os.path.join(exp_ckpt_path, "best_surrogate.pt"), weights_only=False))
        print(f"Loaded surrogate from {exp_ckpt_path}")
        return surrogate
    else:
        print(f"Model will be saved to {exp_ckpt_path}")

        builder = BatchedINRBuilder(
            sidelen=size,
            hidden_features=inr_hidden_features,
            hidden_layers=inr_hidden_layers,
            first_omega_0=inr_first_omega_0,
            hidden_omega_0=inr_first_omega_0,
            c_out=c_out,
            steps=5000,
            lr=5e-4,
            amp=True,
            device=device,
        )
        
        # Curriculum learning for cls_weight: delay then ramp up
        cls_delay_steps = kwargs.get("cls_delay_steps", int(0.2 * epochs * len(trainloader)))  # delay before cls starts
        cls_warmup_steps = kwargs.get("cls_warmup_steps", int(0.3 * epochs * len(trainloader))) # start early stopping

        cls_scheduler = CurriculumClsWeight(
            target_weight=lam_cls,
            delay_steps=cls_delay_steps, # 0-delay_steps: surrogate only
            warmup_steps=cls_warmup_steps, # delay_steps-delay_steps+warmup_steps: ramp up
        )
        print(f"Curriculum cls_weight: delay={cls_delay_steps}, warmup={cls_warmup_steps}, target={lam_cls}")

        # Get cls phase stabilization parameters from kwargs (with defaults)
        grad_clip_max_norm = kwargs.get("grad_clip_max_norm", 1.0)
        freeze_backbone_on_cls = kwargs.get("freeze_backbone_on_cls", False)
        cls_phase_lr = kwargs.get("cls_phase_lr", lr)
        use_amp = kwargs.get("use_amp", False)

        best_val_accuracy, best_val_loss, surrogate = train_surrogate(
            trainloader=trainloader,
            valloader=valloader,
            base_path=exp_ckpt_path,
            surrogate=surrogate,
            victim=victim,
            builder=builder,
            weight_shapes=weight_shapes,
            bias_shapes=bias_shapes,
            epochs=epochs,
            alpha=alpha,
            lam_der=lam_der,
            lam_inr=lam_inr,
            lam_cls=lam_cls,
            cls_scheduler=cls_scheduler,
            lam_recon=lam_recon,
            lr=lr,
            device=device,
            type=type,
            adv_fd=adv_fd,
            wandb_manager=wandb_manager,
            patience=patience,
            plot_path=kwargs.get("exp_plot_path", "."),
            # Cls phase stabilization parameters
            grad_clip_max_norm=grad_clip_max_norm,
            freeze_backbone_on_cls=freeze_backbone_on_cls,
            cls_phase_lr=cls_phase_lr,
            surrogate_arch=surrogate_arch,  # Already extracted above
            use_amp=use_amp,
        )

        test_accuracy, test_loss, test_cls_loss = evaluate_surrogate(
            testloader=testloader,
            surrogate=surrogate,
            victim=victim,
            builder=builder,
            weight_shapes=weight_shapes,
            bias_shapes=bias_shapes,
            alpha=alpha,
            lam_der=lam_der,
            lam_inr=lam_inr,
            lam_cls=lam_cls,
            lam_recon=lam_recon,
            device=device,
            type=type,
            adv_fd=adv_fd,
        )
        print(
            f"Test accuracy: {test_accuracy:.4f} | Test loss: {test_loss:.4f} | "
            f"Best val accuracy: {best_val_accuracy:.4f} | Best val loss: {best_val_loss:.4f}"
        )
        if wandb_manager:
            wandb_manager.log_summary({
                "test/accuracy": test_accuracy,
                "test/loss": test_loss,
                "best_val/accuracy": best_val_accuracy,
                "best_val/loss": best_val_loss,
            })

        # load best surrogate
        # surrogate.load_state_dict(torch.load(os.path.join(exp_ckpt_path, "best_surrogate.pt"), weights_only=False))
        return surrogate


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="mnist")
    parser.add_argument("--wandb_project", type=str, default="i2i-surrogate")
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lam_der", type=float, default=0.01)
    parser.add_argument("--lam_inr", type=float, default=1.0)
    parser.add_argument("--lam_cls", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--type", type=str, default='FD', choices=['FD', 'Naive'])
    parser.add_argument("--victim_model", type=str, default='nft', choices=['nft', 'nfn'])
    parser.add_argument("--exp_ckpt_path", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (epochs without improvement)")
    # Cls phase stabilization parameters
    parser.add_argument("--grad_clip_max_norm", type=float, default=1.0,
                        help="Max gradient norm for clipping (prevents explosion when cls kicks in)")
    parser.add_argument("--freeze_backbone_on_cls", action="store_true", default=True,
                        help="Freeze backbone when cls phase starts, only train head")
    parser.add_argument("--no_freeze_backbone", dest="freeze_backbone_on_cls", action="store_false",
                        help="Disable backbone freezing (train all layers during cls phase)")
    parser.add_argument("--cls_phase_lr", type=float, default=None,
                        help="Learning rate for cls phase (default: same as --lr)")
    parser.add_argument("--surrogate_arch", type=str, default="cnn_resnet",
                        choices=["mlp", "cnn_resnet", "cnn_vgg", "cnn_unet"],
                        help="Surrogate architecture")
    parser.add_argument("--use_amp", action="store_true", default=False,
                        help="Enable mixed precision training (AMP) for ~1.5-2x speedup. "
                             "loss_der always computed in float32 for numerical stability.")
    args = parser.parse_args()

    # Initialize wandb manager for standalone execution
    wandb_manager = WandbManager(enabled=args.wandb)
    if args.wandb:
        run_name = wandb_manager.generate_run_name(
            dataset=args.dataset_name,
            model=args.victim_model,
            training_type=f"i2i_surrogate_{args.type}",
        )
        wandb_manager.init_run(
            name=run_name,
            group=f"i2i_surrogate_{args.type}_{args.dataset_name}",
            tags=wandb_manager.generate_tags(
                dataset=args.dataset_name,
                model=args.victim_model,
                training_type=f"i2i_surrogate_{args.type}",
            ),
            config=dict(
                dataset=args.dataset_name,
                type=args.type,
                lr=args.lr,
                lam_der=args.lam_der,
                lam_inr=args.lam_inr,
                lam_cls=args.lam_cls,
                alpha=args.alpha,
                epochs=args.epochs,
                patience=args.patience,
                victim_model=args.victim_model,
                # Cls phase stabilization
                grad_clip_max_norm=args.grad_clip_max_norm,
                freeze_backbone_on_cls=args.freeze_backbone_on_cls,
                cls_phase_lr=args.cls_phase_lr,
                surrogate_arch=args.surrogate_arch,
                use_amp=args.use_amp,
            ),
            job_type="training",
        )

    try:
        main(
            dataset_name=args.dataset_name,
            wandb_project=args.wandb_project,
            lr=args.lr,
            lam_der=args.lam_der,
            lam_inr=args.lam_inr,
            lam_cls=args.lam_cls,
            alpha=args.alpha,
            type=args.type,
            victim_model=args.victim_model,
            device=device,
            exp_ckpt_path=args.exp_ckpt_path,
            epochs=args.epochs,
            patience=args.patience,
            wandb_manager=wandb_manager,
            # Cls phase stabilization parameters
            grad_clip_max_norm=args.grad_clip_max_norm,
            freeze_backbone_on_cls=args.freeze_backbone_on_cls,
            cls_phase_lr=args.cls_phase_lr,
            surrogate_arch=args.surrogate_arch,
            use_amp=args.use_amp,
        )
    finally:
        wandb_manager.finish_run()
