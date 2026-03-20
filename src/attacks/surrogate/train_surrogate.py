import os
import torch
import torch.autograd.forward_ad as fwAD

from tqdm import tqdm
from torch import nn
from typing import Optional
from torch.amp import autocast

from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures
from .utils import get_inr_param_count_from_shapes, unflatten_to_wsfeat, SurrogateAttacker
from utils.wandb_manager import WandbManager


class MLP(nn.Module):
    def __init__(self, in_features, out_features, hidden_features, hidden_layers):
        super(MLP, self).__init__()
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


class SurrogateTrainer:
    def __init__(self, 
                 dataset_name, 
                 victim_wrapped, 
                 builder, 
                 dataloader, 
                 exp_ckpt_path, 
                 lam_inr=1.0, lam_der=1.0, lam_cls=1.0, lam_recon=0.0, lam_emb=1.0, alpha=0.6/7, epochs=100, lr=5e-4,
                 device='cuda',
                 patience=10,
                 wandb_manager=None,
                 log_image_interval=100,
                 type='FD',
                 pgd_aug=False,
                 n_aug=0,
                 **kwargs,):
        
        self.dataset_name = dataset_name
        self.victim = victim_wrapped
        self.builder = builder
        self.trainloader, self.valloader, self.testloader = dataloader
        self.exp_ckpt_path = exp_ckpt_path
        self.lam_inr = lam_inr
        self.lam_der = lam_der
        self.lam_cls = lam_cls
        self.lam_recon = lam_recon
        self.lam_emb = lam_emb
        self.alpha = alpha
        self.epochs = epochs
        self.lr = lr
        self.type = type
        self.patience = patience
        self.wandb_manager = wandb_manager
        self.device = device
        self.if_FD = type == 'FD'
        self.if_i2i = kwargs['attack_type'].startswith("i2i")
        self.exp_plot_path = kwargs['exp_plot_path']
        self.n_aug = n_aug
        if self.n_aug > 0:
            from attacks.run_attacks import DEFAULT_EPS
            self.aug_eps = DEFAULT_EPS[self.dataset_name]  # image-space noise augmentation for OOD robustness
            print(f"Using image augmentation with eps={self.aug_eps} and n_aug={self.n_aug}")

        self.pgd_aug = pgd_aug
        self.init_surrogate()
        
        if self.pgd_aug:
            from attacks.attack_methods import get_attacker
            print(f"[Surrogate Training] Using PGD augmentation with norm={kwargs.get('norm', 'linf')}")
            self.surr_attacker = SurrogateAttacker(if_i2i=self.if_i2i, surrogate=self.surrogate, victim=self.victim, weight_shapes=self.weight_shapes, bias_shapes=self.bias_shapes)
            self.attack = get_attacker(self.surr_attacker, self.dataset_name, kwargs={"steps": kwargs.get("surr_train_steps", 5), "norm": kwargs.get("norm", "linf"), "attack_space": kwargs['attack_space']})

        self.log_image_interval = log_image_interval if self.if_i2i else 0
        self.step = self.step_i2i if self.if_i2i else self.step_i2e

    def init_surrogate(self):
        c_out = 3 if self.dataset_name == "cifar" else 1
        size = 32 if self.dataset_name == "cifar" else 28

        if self.if_i2i:
            sample_batch = next(iter(self.trainloader))
            sample_wsfeat = WeightSpaceFeatures(*sample_batch[0]).to("cpu")
            self.weight_shapes = [tuple(w.shape[1:]) for w in sample_wsfeat.weights]
            self.bias_shapes = [tuple(b.shape[1:]) for b in sample_wsfeat.biases]
            total_params = get_inr_param_count_from_shapes(self.weight_shapes, self.bias_shapes)
            print(f"Total INR params per sample: {total_params}")
            out_features = total_params
            self.victim.eval()
        else: 
            self.weight_shapes, self.bias_shapes = None, None
            out_features = self.victim.get_embedding_dim()

        self.surrogate = MLP(
            in_features=c_out * size * size,
            out_features=out_features,
            hidden_features=512,
            hidden_layers=3,
        ).cuda()


    def flatten_wsfeat(self, wsfeat: WeightSpaceFeatures) -> torch.Tensor:
        """Flatten WeightSpaceFeatures to (batch, total_params) tensor."""
        batch_size = wsfeat.weights[0].shape[0]
        parts = []
        for w in wsfeat.weights:
            parts.append(w.reshape(batch_size, -1))
        for b in wsfeat.biases:
            parts.append(b.reshape(batch_size, -1))
        return torch.cat(parts, dim=1)


    def perturb_weight(self, weight, alpha=0.001):
        """Perturb weight with uniform noise in [-alpha, alpha]."""
        noise = 2 * alpha * torch.rand_like(weight) - alpha
        return weight + noise


    def step_i2e(self, batch, celoss, device='cuda', eval=False):
        params, init_params, imgs, embs, labels = batch

        device = torch.device("cuda")
        labels = labels.to(device)
        imgs = imgs.to(device)   
        # embs = embs.to(device)   
        params = tuple([[i.to(device) for i in inr] for inr in params])
        batch_size = labels.shape[0]

        # Detach to prevent unnecessary gradient computation through the frozen victim encoder.
        embs = self.victim.encode(WeightSpaceFeatures(*params)).detach()
        flat_embs = embs.view(batch_size, -1)
        flat_x = imgs.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)
        pred_embs = self.surrogate(flat_x)                       # (B, E)
        
        loss_emb = (pred_embs - flat_embs).pow(2).mean()
        y_pred = self.victim.classify_embedding(pred_embs)

        loss_cls = celoss(y_pred, labels)

        loss = self.lam_emb * loss_emb + self.lam_cls * loss_cls

        if self.if_FD:
            # Weight-space perturbation
            params = WeightSpaceFeatures(*params).to(device)
            perturbed_params = params.map(lambda w: self.perturb_weight(w, alpha=self.alpha))
            perturbed_params = perturbed_params.to(device) # \theta'

            with torch.no_grad():
                perturbed_embs = self.victim.encode(perturbed_params)  # h' (B, E)
                # Render BOTH original and perturbed INR to correctly compute delta_x.
                # Using imgs directly as the baseline introduces SIREN reconstruction error
                # (|render(θ*) - imgs| / alpha), which gets amplified by 1/alpha.
                original_imgs_recon = self.builder.build_img_from_wts_and_bs((params.weights, params.biases))
                perturbed_imgs_recon = self.builder.build_img_from_wts_and_bs((perturbed_params.weights, perturbed_params.biases))
                x_orig_recon = torch.permute(original_imgs_recon, (0, 3, 1, 2)).to(device) * 2.0 - 1.0
                x_p = torch.permute(perturbed_imgs_recon, (0, 3, 1, 2)).to(device) * 2.0 - 1.0 # x'

            # Pure J_render * Δθ, no reconstruction noise
            delta_x = ((x_p - x_orig_recon) / self.alpha).detach()              # (B,C,H,W)
            delta_emb = ((perturbed_embs - flat_embs) / self.alpha).detach()   # (B, E) 

            flat_delta_x = delta_x.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)
            with fwAD.dual_level():
                dual_input = fwAD.make_dual(flat_x, flat_delta_x)
                _, d_hat = fwAD.unpack_dual(self.surrogate(dual_input))  # (B, E)

            loss_der = (d_hat - delta_emb).pow(2).mean()

            # OOD robustness: also match Jacobian at noise-augmented inputs.
            if not eval:
                if (self.n_aug > 0 and self.aug_eps > 0.0) or self.pgd_aug:
                    if self.pgd_aug:
                        imgs_aug = self.attack(imgs, labels)
                        self.victim.eval()
                    else:
                        noise = torch.empty(self.n_aug, *imgs.shape, device=imgs.device).uniform_(-self.aug_eps, self.aug_eps)
                        imgs_aug = (imgs.unsqueeze(0) + noise).clamp(-1.0, 1.0).flatten(0, 1)  # (n_aug*B, C, H, W)

                    n = 1 if self.pgd_aug else self.n_aug
                    flat_x_aug = imgs_aug.permute(0, 2, 3, 1).contiguous().view(-1, flat_x.shape[-1])

                    with fwAD.dual_level():
                        dual_aug = fwAD.make_dual(flat_x_aug, flat_delta_x.repeat(n, 1))
                        _, d_hat_aug = fwAD.unpack_dual(self.surrogate(dual_aug))
                    aug_loss = (d_hat_aug - delta_emb.repeat(n, 1)).pow(2).mean()
                    loss_der = (loss_der + aug_loss) * 0.5

            loss = loss + self.lam_der * loss_der

        metrics = {
            "loss": float(loss.item()),
            "emb": float(loss_emb.item()),
            "cls": float(loss_cls.item()),
            "der": float(loss_der.item()) if self.if_FD else 0.0,
            "acc": float((y_pred.argmax(dim=1) == labels).float().mean().item()),
        }
        return loss, metrics
    
    def step_i2i(self, batch, celoss, device='cuda', eval=False):
        """
        One training/eval step for i2i-fd surrogate.

        Loss = lam_inr * ||pred_inr - target_inr||^2
            + lam_der * ||d_pred/d_x - d_target/d_x||^2  (FD only)
            + lam_cls * CrossEntropy(clf(embed(pred_inr)), label)
        """
        params, init_params, imgs, labels = batch
        labels = labels.to(device)
        imgs = imgs.to(device)  # (B, C, H, W) in [-1, 1]
        params = tuple([[i.to(device) for i in inr] for inr in params])
        # init_params = tuple([[i.to(device) for i in inr] for inr in init_params])
        batch_size = labels.shape[0]

        # Get target INR weights as flat vector
        target_wsfeat = WeightSpaceFeatures(*params).to(device)
        flat_target_inr = self.flatten_wsfeat(target_wsfeat)  # (B, total_params)

        # Surrogate prediction: Image -> INR weights
        flat_x = imgs.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)
        pred_inr_flat = self.surrogate(flat_x)  # (B, total_params)

        # INR reconstruction loss
        # loss_inr = (pred_inr_flat - flat_target_inr).pow(2).mean()
        loss_inr = torch.nn.functional.mse_loss(pred_inr_flat, flat_target_inr)
        pred_wsfeat = unflatten_to_wsfeat(pred_inr_flat, self.weight_shapes, self.bias_shapes)

        y_pred = self.victim(pred_wsfeat)
        loss_cls = celoss(y_pred, labels)
        
        # with torch.no_grad():
        pred_imgs = self.builder.build_img_from_wts_and_bs(pred_wsfeat, if_wsfeat=True, requires_grad=True)
        pred_imgs = pred_imgs.permute(0, 3, 1, 2) * 2.0 - 1.0  # [-1, 1] 범위
        loss_img_recon = torch.nn.functional.mse_loss(pred_imgs, imgs)

        loss = self.lam_inr * loss_inr + self.lam_cls * loss_cls + self.lam_recon * loss_img_recon

        loss_der = torch.tensor(0.0, device=device)
        
        if self.if_FD:
            # Weight-space perturbation for finite difference
            perturbed_wsfeat = target_wsfeat.map(lambda w: self.perturb_weight(w, alpha=self.alpha))
            perturbed_wsfeat = perturbed_wsfeat.to(device)
            flat_perturbed_inr = self.flatten_wsfeat(perturbed_wsfeat)

            with torch.no_grad():
                # Render BOTH original and perturbed INR to correctly compute delta_x.
                # Using imgs directly as the baseline introduces SIREN reconstruction error
                # (|render(θ*) - imgs| / alpha), which gets amplified by 1/alpha.
                original_imgs_recon = self.builder.build_img_from_wts_and_bs(
                    (target_wsfeat.weights, target_wsfeat.biases)
                )
                perturbed_imgs_recon = self.builder.build_img_from_wts_and_bs(
                    (perturbed_wsfeat.weights, perturbed_wsfeat.biases)
                )
                x_orig_recon = torch.permute(original_imgs_recon, (0, 3, 1, 2)).to(device) * 2.0 - 1.0
                x_p = torch.permute(perturbed_imgs_recon, (0, 3, 1, 2)).to(device) * 2.0 - 1.0

            # Finite difference targets: pure J_render * Δθ, no reconstruction noise
            delta_x = ((x_p - x_orig_recon) / self.alpha).detach()  # (B, C, H, W)
            delta_inr = ((flat_perturbed_inr - flat_target_inr) / self.alpha).detach()  # (B, total_params)

            # Forward-mode AD to compute Jacobian-vector product
            flat_delta_x = delta_x.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)
            with fwAD.dual_level():
                dual_input = fwAD.make_dual(flat_x, flat_delta_x)
                _, d_hat = fwAD.unpack_dual(self.surrogate(dual_input))  # (B, total_params)

            loss_der = (d_hat - delta_inr).pow(2).mean()

            # OOD robustness: also match Jacobian at noise-augmented inputs so that
            # J_S(x+noise) ≈ J_fit, keeping gradient accurate at adversarial images.
            if not eval:
                if (self.n_aug > 0 and self.aug_eps > 0.0) or self.pgd_aug:
                    if self.pgd_aug:
                        imgs_aug = self.attack(imgs, labels)
                        self.victim.eval()
                    else:
                        noise = torch.empty(self.n_aug, *imgs.shape, device=imgs.device).uniform_(-self.aug_eps, self.aug_eps)
                        imgs_aug = (imgs.unsqueeze(0) + noise).clamp(-1.0, 1.0).flatten(0, 1)

                    n = 1 if self.pgd_aug else self.n_aug
                    flat_x_aug = imgs_aug.permute(0, 2, 3, 1).contiguous().view(-1, flat_x.shape[-1])
                    with fwAD.dual_level():
                        dual_aug = fwAD.make_dual(flat_x_aug, flat_delta_x.repeat(n, 1))
                        _, d_hat_aug = fwAD.unpack_dual(self.surrogate(dual_aug))
                    aug_loss = (d_hat_aug - delta_inr.repeat(n, 1)).pow(2).mean()
                    loss_der = (loss_der + aug_loss) * 0.5

            loss = loss + self.lam_der * loss_der

        metrics = {
            "loss": float(loss.item()),
            "inr": float(loss_inr.item()),
            "cls": float(loss_cls.item()),
            "der": float(loss_der.item()) if self.if_FD else 0.0,
            "recon": float(loss_img_recon.item()),
            "acc": float((y_pred.argmax(dim=1) == labels).float().mean().item()),
        }

        return loss, metrics
    
    def train_surrogate(self):

        opt = torch.optim.AdamW(self.surrogate.parameters(), lr=self.lr, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
        celoss = nn.CrossEntropyLoss()
        global_step = 0
        best_val_accuracy = 0.0
        best_val_loss = float('inf')
        epochs_without_improvement = 0
        self.surrogate.train()

        for epoch in range(self.epochs):
            epoch_loss = 0
            for b_idx, batch in enumerate(self.trainloader):
                opt.zero_grad(set_to_none=True)
                with autocast('cuda', enabled=False):
                    loss, metrics = self.step( batch=batch, celoss=celoss, )
                loss.backward()
                opt.step()

                if self.wandb_manager:
                    self.wandb_manager.log(metrics, step=global_step)

                epoch_loss += float(loss.item())
                global_step += 1

                if self.log_image_interval > 0 and (global_step % self.log_image_interval == 0):
                    # Log some reconstructed images
                    self.surrogate.eval()
                    with torch.no_grad():
                        params, init_params, img, label = batch
                        
                        params = tuple([[i.to(self.device) for i in inr] for inr in params])
                        target_wsfeat = WeightSpaceFeatures(*params).to(self.device)

                        flat_x = img.permute(0, 2, 3, 1).contiguous().view(img.shape[0], -1).to(self.device)
                        flat_pred_inr = self.surrogate(flat_x)
                        pred_wsfeat = unflatten_to_wsfeat(flat_pred_inr, self.weight_shapes, self.bias_shapes)

                        self.builder.visualize_reconstruction(wts_and_bs=target_wsfeat, wts_and_bs_adv=pred_wsfeat, x=img, plot_dir=self.exp_plot_path, object="Predicted", title=f"train_{global_step}")
                    self.surrogate.train()

            val_result = self.evaluate_surrogate(self.valloader)
            print(
                f"Epoch {epoch} | Train Loss: {epoch_loss:.4f} | "
                f"Val Result: {dict(val_result)}",
                flush=True
            )

            if self.wandb_manager:
                self.wandb_manager.log(val_result, step=global_step)

            if val_result['acc'] > best_val_accuracy:
                print(
                    f"Best val accuracy updated at epoch {epoch}: "
                    f"{best_val_accuracy:.4f} -> {val_result['acc']:.4f} | loss={val_result['loss']:.4f}",
                    flush=True
                )
                best_val_accuracy = val_result['acc']
                best_val_loss = val_result['loss']
                epochs_without_improvement = 0
                torch.save(self.surrogate.state_dict(), os.path.join(self.exp_ckpt_path, "best.pt"))
            else:
                epochs_without_improvement += 1
                print(f"No improvement for {epochs_without_improvement} epoch(s) (patience={self.patience})", flush=True)
                if epochs_without_improvement >= self.patience:
                    print(f"Early stopping triggered at epoch {epoch}. Best val accuracy: {best_val_accuracy:.4f}", flush=True)
                    break

        torch.save(self.surrogate.state_dict(), os.path.join(self.exp_ckpt_path, f"final.pt"))
        return best_val_accuracy, best_val_loss
    
    def evaluate_surrogate(self, dataloader):
        self.surrogate.eval()
        celoss = nn.CrossEntropyLoss()
        total_res = {}
        with torch.no_grad():
            for batch in dataloader:
                with autocast('cuda', enabled=False):
                    _, metrics = self.step( batch=batch, celoss=celoss, eval=True)

                for k, v in metrics.items():
                    if k not in total_res:
                        total_res[k] = 0.0
                    total_res[k] += float(v)
        self.surrogate.train()
        for k in total_res:
            total_res[k] /= max(len(dataloader), 1)
        return total_res    
    
    
def main(
         wandb_manager: Optional[WandbManager] = None,
         type='FD',
         **kwargs,
         ):
    
    trainer = SurrogateTrainer(**kwargs, type=type, wandb_manager=wandb_manager)

    exp_ckpt_path = kwargs['exp_ckpt_path']
    if os.path.exists(os.path.join(exp_ckpt_path, "best.pt")):
        trainer.surrogate.load_state_dict(torch.load(os.path.join(exp_ckpt_path, "best.pt"), weights_only=False))
        print(f"Loaded surrogate from {os.path.join(exp_ckpt_path, 'best.pt')}")
    else:
        print(f"Model will be saved to {exp_ckpt_path}")
        best_val_accuracy, best_val_loss = trainer.train_surrogate()
        test_result = trainer.evaluate_surrogate(trainer.testloader)

        print(
            f"Test accuracy: {test_result['acc']:.4f} | Test loss: {test_result['loss']:.4f} | "
            f"Best val accuracy: {best_val_accuracy:.4f} | Best val loss: {best_val_loss:.4f}"
        )
        if wandb_manager:
            wandb_manager.log_summary({
                "test/accuracy": test_result['acc'],
                "test/loss": test_result['loss'],
                "best_val/accuracy": best_val_accuracy,
                "best_val/loss": best_val_loss,
            })

    surrogate = SurrogateAttacker(if_i2i=trainer.if_i2i, surrogate=trainer.surrogate, victim=trainer.victim, weight_shapes=trainer.weight_shapes, bias_shapes=trainer.bias_shapes)
    return surrogate

