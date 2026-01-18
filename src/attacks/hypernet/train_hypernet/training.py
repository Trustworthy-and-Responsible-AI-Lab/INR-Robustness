'''Implements a generic training loop.
'''

import torch
import torch.cuda.amp as amp
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
import numpy as np
import os
from typing import Optional
from torchvision.utils import make_grid

from utils.wandb_manager import WandbManager


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve."""
    def __init__(self, patience=10, min_delta=1e-5, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, loss):
        if self.best_loss is None:
            self.best_loss = loss
        elif self.mode == 'min':
            if loss < self.best_loss - self.min_delta:
                self.best_loss = loss
                self.counter = 0
            else:
                self.counter += 1
        else:
            if loss > self.best_loss + self.min_delta:
                self.best_loss = loss
                self.counter = 0
            else:
                self.counter += 1

        if self.counter >= self.patience:
            self.early_stop = True

        return self.early_stop


def lin2img(tensor, image_resolution=None):
    """Convert linear tensor to image format."""
    if image_resolution is None:
        side = int(np.sqrt(tensor.shape[1]))
        image_resolution = (side, side)
    batch_size, num_samples, channels = tensor.shape
    return tensor.permute(0, 2, 1).view(batch_size, channels, *image_resolution)


def log_reconstruction_images(model, model_input, gt, wandb_manager, epoch, image_resolution,
                              prefix='train_', save_dir=None, total_steps=None, enable_fd=False,
                              alpha=0.001, builder=None, convert_fn=None):
    """Log reconstruction images to wandb and optionally save locally.

    If FD is enabled, also logs perturbed images and their reconstructions.
    Grid layout: GT | Pred | Perturbed | Pred(Perturbed)
    """
    model.eval()
    with torch.no_grad():
        model_output = model(model_input)

        gt_img = lin2img(gt['img'], image_resolution)
        pred_img = lin2img(model_output['model_out'], image_resolution)

        if enable_fd and builder is not None and convert_fn is not None:
            # Show FD perturbation visualization
            from attacks.hypernet.train_hypernet.loss_functions import perturb_inr_params

            # Get original INR parameters
            hypo_params = model_output['hypo_params']
            batch_size = gt_img.shape[0]

            # Perturb INR parameters
            perturbed_params = perturb_inr_params(hypo_params, alpha=alpha)

            # Render perturbed INR to get perturbed image
            perturbed_wsfeat = convert_fn(perturbed_params)
            perturbed_rendered = builder.build_img_from_wts_and_bs(perturbed_wsfeat, if_wsfeat=True)
            # perturbed_rendered is (B, H, W, C), need to convert to (B, C, H, W)
            perturbed_img = perturbed_rendered.permute(0, 3, 1, 2)

            # Get reconstruction from perturbed image
            img_sparse_perturbed = perturbed_img.clone()
            perturbed_model_input = {k: v.clone() if isinstance(v, torch.Tensor) else v
                                    for k, v in model_input.items()}
            perturbed_model_input['img_sparse'] = img_sparse_perturbed

            perturbed_model_output = model(perturbed_model_input)
            pred_perturbed_img = lin2img(perturbed_model_output['model_out'], image_resolution)

            # Create 4-way comparison: GT | Pred | Perturbed | Pred(Perturbed)
            comparison = torch.cat((gt_img, pred_img, perturbed_img, pred_perturbed_img), dim=-1)
            grid = make_grid(comparison[:8], nrow=2, scale_each=False, normalize=True)

            # Compute metrics for both original and perturbed
            mse_orig = ((pred_img - gt_img) ** 2).mean()
            psnr_orig = 10 * torch.log10(1.0 / mse_orig) if mse_orig > 0 else torch.tensor(float('inf'))

            mse_pert = ((pred_perturbed_img - perturbed_img) ** 2).mean()
            psnr_pert = 10 * torch.log10(1.0 / mse_pert) if mse_pert > 0 else torch.tensor(float('inf'))

            # Perturbation magnitude
            pert_mag = ((perturbed_img - gt_img) ** 2).mean().sqrt()

        else:
            # Original behavior: GT | Pred
            comparison = torch.cat((gt_img, pred_img), dim=-1)
            grid = make_grid(comparison[:8], nrow=2, scale_each=False, normalize=True)

            mse_orig = ((pred_img - gt_img) ** 2).mean()
            psnr_orig = 10 * torch.log10(1.0 / mse_orig) if mse_orig > 0 else torch.tensor(float('inf'))

        # Save locally for debugging (always works regardless of wandb)
        if save_dir is not None:
            from torchvision.utils import save_image
            recon_dir = os.path.join(save_dir, 'reconstructions')
            os.makedirs(recon_dir, exist_ok=True)
            save_image(grid, os.path.join(recon_dir, f'epoch_{epoch:04d}.png'))
            print(f"[Epoch {epoch}] Saved reconstruction to {recon_dir}/epoch_{epoch:04d}.png")

        # Log to wandb (use total_steps for consistent step ordering)
        if wandb_manager is not None and wandb_manager.is_active:
            step_to_use = total_steps if total_steps is not None else None
            wandb_manager.log_image(f'{prefix}reconstruction', grid, step=step_to_use)

            # Log metrics
            metrics = {
                f'{prefix}recon_mse': mse_orig.item(),
                f'{prefix}recon_psnr': psnr_orig.item()
            }

            if enable_fd and builder is not None and convert_fn is not None:
                metrics.update({
                    f'{prefix}recon_mse_perturbed': mse_pert.item(),
                    f'{prefix}recon_psnr_perturbed': psnr_pert.item(),
                    f'{prefix}perturbation_magnitude': pert_mag.item()
                })

            wandb_manager.log(metrics, step=step_to_use)

    model.train()


def train(model, train_dataloader, epochs, lr, steps_til_summary, epochs_til_checkpoint, model_dir, loss_fn,
          summary_fn, val_dataloader=None, double_precision=False, clip_grad=False, use_lbfgs=False, loss_schedules=None,
          wandb_manager: Optional[WandbManager] = None, image_resolution=None, epochs_til_image_log=10,
          use_amp=True, early_stopping_patience=30, early_stopping_start_epoch=0,
          lr_decay_epoch=None, lr_decay_factor=0.1, enable_fd=False, alpha=0.001, builder=None, convert_fn=None):
    """
    Training loop with mixed precision, cosine annealing LR, and early stopping.

    Args:
        use_amp: Use automatic mixed precision (default True)
        early_stopping_patience: Stop if no improvement for this many epochs (default 20)
        early_stopping_start_epoch: Don't check early stopping before this epoch (default 0)
        lr_decay_epoch: Epoch at which to decay LR (None = no decay, use with curriculum)
        lr_decay_factor: Factor to multiply LR by at lr_decay_epoch (default 0.1 = 10x smaller)
    """
    optim = torch.optim.Adam(lr=lr, params=model.parameters())

    # copy settings from Raissi et al. (2019) and here
    # https://github.com/maziarraissi/PINNs
    if use_lbfgs:
        optim = torch.optim.LBFGS(lr=lr, params=model.parameters(), max_iter=50000, max_eval=50000,
                                  history_size=50, line_search_fn='strong_wolfe')

    # Learning rate scheduler (for phase 1: reconstruction)
    # If lr_decay_epoch is set, use cosine annealing until that epoch, then decay
    if lr_decay_epoch is not None:
        scheduler = CosineAnnealingLR(optim, T_max=lr_decay_epoch, eta_min=lr * 0.1)
    else:
        scheduler = CosineAnnealingLR(optim, T_max=epochs, eta_min=lr * 0.01)

    lr_decayed = False  # Track if LR decay has been applied

    # Mixed precision scaler
    scaler = amp.GradScaler(enabled=use_amp and not use_lbfgs)

    # Early stopping
    early_stopper = EarlyStopping(patience=early_stopping_patience, min_delta=1e-5, mode='max')

    os.makedirs(model_dir, exist_ok=True)

    summaries_dir = os.path.join(model_dir, 'summaries')
    os.makedirs(summaries_dir, exist_ok=True)

    checkpoints_dir = os.path.join(model_dir, 'checkpoints')
    os.makedirs(checkpoints_dir, exist_ok=True)

    total_steps = 0
    total_batches = len(train_dataloader) * epochs
    train_losses = []
    last_model_input = None
    last_gt = None
    best_epoch_loss = float('inf')

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_cls_loss, epoch_acc = 0.0, 0.0
        epoch_steps = 0

        if not epoch % epochs_til_checkpoint and epoch:
            torch.save(model.state_dict(),
                       os.path.join(checkpoints_dir, 'model_epoch_%04d.pth' % epoch))
            np.savetxt(os.path.join(checkpoints_dir, 'train_losses_epoch_%04d.txt' % epoch),
                       np.array(train_losses))

        for step, (model_input, gt) in enumerate(train_dataloader):
            start_time = time.time()

            model_input = {key: value.cuda(non_blocking=True) for key, value in model_input.items()}
            gt = {key: value.cuda(non_blocking=True) for key, value in gt.items()}

            # Save for epoch-end image logging
            if step == 0:
                last_model_input = {k: v.clone() for k, v in model_input.items()}
                last_gt = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in gt.items()}

            if double_precision:
                model_input = {key: value.double() for key, value in model_input.items()}
                gt = {key: value.double() for key, value in gt.items()}

            if use_lbfgs:
                def closure():
                    optim.zero_grad()
                    model_output = model(model_input)
                    losses = loss_fn(model_output, gt)
                    train_loss = 0.
                    for loss_name, loss in losses.items():
                        train_loss += loss.mean()
                    train_loss.backward()
                    return train_loss
                optim.step(closure)

            # Inject model_input into loss_fn if it supports it (for FD loss)
            if hasattr(loss_fn, 'set_model_input'):
                loss_fn.set_model_input(model_input)

            # Mixed precision forward pass
            with amp.autocast(enabled=use_amp and not use_lbfgs):
                model_output = model(model_input)
                losses = loss_fn(model_output, gt)

                train_loss = 0.
                cls_loss, acc = 0., 0.
                loss_strs = []
                # Entries to skip when computing total loss (logging-only)
                log_only_prefixes = ('raw_', 'recon_scale_', 'current_cls_', 'accuracy')

                for loss_name, loss in losses.items():
                    if isinstance(loss, (float, int)):
                        single_loss = torch.tensor(loss, device=model_output['model_out'].device)
                    elif isinstance(loss, torch.Tensor):
                        single_loss = loss.mean() if loss.numel() > 1 else loss
                    else:
                        single_loss = torch.as_tensor(loss, device=model_output['model_out'].device)

                    if loss_schedules is not None and loss_name in loss_schedules:
                        weight = loss_schedules[loss_name](total_steps)
                        if wandb_manager is not None:
                            wandb_manager.log({loss_name + "_weight": weight})
                        single_loss *= weight

                    if wandb_manager is not None:
                        wandb_manager.log({loss_name: single_loss.item()})

                    loss_strs.append(f"{loss_name}={single_loss.item():.6f}")

                    # Skip logging-only entries from total loss
                    if loss_name.startswith(log_only_prefixes):
                        continue

                    train_loss += single_loss
                cls_loss_val = losses.get('cls_loss', torch.tensor(0.))
                cls_loss += cls_loss_val.mean().item() if isinstance(cls_loss_val, torch.Tensor) else float(cls_loss_val)
                acc_val = losses.get('accuracy', 0.)
                acc += acc_val.item() if isinstance(acc_val, torch.Tensor) else float(acc_val)

            train_losses.append(train_loss.item())
            epoch_loss += train_loss.item()
            epoch_cls_loss += cls_loss
            epoch_acc += acc
            epoch_steps += 1

            if wandb_manager is not None:
                wandb_manager.log({"total_train_loss": train_loss.item(), "lr": optim.param_groups[0]['lr']})

            if not use_lbfgs:
                optim.zero_grad()
                # Mixed precision backward
                scaler.scale(train_loss).backward()

                if clip_grad:
                    scaler.unscale_(optim)
                    if isinstance(clip_grad, bool):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)

                scaler.step(optim)
                scaler.update()

            iter_time = time.time() - start_time
            # Log every iteration
            print(f"[Epoch {epoch}/{epochs}] [Step {step}/{len(train_dataloader)}] "
                  f"[{total_steps}/{total_batches}] total_loss={train_loss.item():.6f} "
                  f"{' '.join(loss_strs)} lr={optim.param_groups[0]['lr']:.2e} time={iter_time:.3f}s", flush=True)

            if not total_steps % steps_til_summary:
                torch.save(model.state_dict(),
                           os.path.join(checkpoints_dir, 'model_current.pth'))
                summary_fn(model, model_input, gt, model_output, wandb_manager, total_steps)

                if val_dataloader is not None:
                    print("Running validation set...")
                    model.eval()
                    with torch.no_grad():
                        val_losses_dict = {}
                        val_count = 0
                        for (model_input, gt) in val_dataloader:
                            model_input = {key: value.cuda() for key, value in model_input.items()}
                            gt = {key: value.cuda() for key, value in gt.items()}
                            model_output = model(model_input)
                            val_loss = loss_fn(model_output, gt)
                            # Accumulate each loss component
                            for loss_name, loss_val in val_loss.items():
                                if loss_name not in val_losses_dict:
                                    val_losses_dict[loss_name] = 0.0
                                if isinstance(loss_val, torch.Tensor):
                                    val_losses_dict[loss_name] += loss_val.mean().item()
                                else:
                                    val_losses_dict[loss_name] += float(loss_val)
                            val_count += 1

                        if wandb_manager is not None and val_count > 0:
                            # Log average of each loss component
                            val_metrics = {f"val_{k}": v / val_count for k, v in val_losses_dict.items()}
                            val_metrics["val_total_loss"] = sum(val_losses_dict.values()) / val_count
                            wandb_manager.log(val_metrics)
                    model.train()

            total_steps += 1

        # Step the scheduler at end of each epoch (only before lr_decay_epoch)
        if lr_decay_epoch is None or epoch < lr_decay_epoch:
            scheduler.step()

        # Apply LR decay at lr_decay_epoch (for phase 2: classification fine-tuning)
        if lr_decay_epoch is not None and epoch == lr_decay_epoch and not lr_decayed:
            old_lr = optim.param_groups[0]['lr']
            new_lr = lr * lr_decay_factor  # Decay from initial LR, not current
            for param_group in optim.param_groups:
                param_group['lr'] = new_lr
            lr_decayed = True
            print(f"[Epoch {epoch}] LR decayed: {old_lr:.2e} -> {new_lr:.2e} (factor={lr_decay_factor})")
            if wandb_manager is not None:
                wandb_manager.log({"lr_decay_applied": 1.0})

        # Log reconstruction images every epochs_til_image_log epochs
        if epoch % epochs_til_image_log == 0 and last_model_input is not None and image_resolution is not None:
            log_reconstruction_images(model, last_model_input, last_gt, wandb_manager, epoch, image_resolution,
                                      save_dir=model_dir, total_steps=total_steps,
                                      enable_fd=enable_fd, alpha=alpha, builder=builder, convert_fn=convert_fn)
            print(f"[Epoch {epoch}] Logged reconstruction images", flush=True)

        # Save best model based on total loss
        avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
        avg_epoch_cls_loss = epoch_cls_loss / max(epoch_steps, 1)
        avg_epoch_acc = epoch_acc / max(epoch_steps, 1)

        if avg_epoch_loss < best_epoch_loss:
            best_epoch_loss = avg_epoch_loss
            torch.save(model.state_dict(), os.path.join(checkpoints_dir, 'model_best.pth'))

        # Also save best reconstruction model (at end of pure reconstruction phase)
        if epoch == early_stopping_start_epoch - 1:
            torch.save(model.state_dict(), os.path.join(checkpoints_dir, 'model_best_recon.pth'))
            print(f"[Epoch {epoch}] Saved best reconstruction model (before cls_loss)")

        if epoch >= early_stopping_start_epoch:
            if early_stopper(avg_epoch_acc):
                print(f"[Early Stopping] No improvement of epoch_acc for {early_stopping_patience} epochs. "
                      f"Best acc: {early_stopper.best_loss:.6f}. Stopping at epoch {epoch}.", flush=True)
                break
        else:
            # Reset early stopper during warmup phase so it starts fresh
            early_stopper.best_loss = None
            early_stopper.counter = 0

    torch.save(model.state_dict(), os.path.join(checkpoints_dir, 'model_final.pth'))
    np.savetxt(os.path.join(checkpoints_dir, 'train_losses_final.txt'),
               np.array(train_losses))
    
    state_dict = torch.load(os.path.join(checkpoints_dir, "model_best.pth"), weights_only=False)
    model.load_state_dict(state_dict)
    return model


class LinearDecaySchedule():
    def __init__(self, start_val, final_val, num_steps):
        self.start_val = start_val
        self.final_val = final_val
        self.num_steps = num_steps

    def __call__(self, iter):
        return self.start_val + (self.final_val - self.start_val) * min(iter / self.num_steps, 1.)
