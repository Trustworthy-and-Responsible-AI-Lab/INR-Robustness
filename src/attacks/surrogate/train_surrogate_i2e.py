import os
import time
import argparse
from typing import Any, Optional
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
import torch
from torch import nn
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.autograd.forward_ad as fwAD
from basemodels.utils.nfn.nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures, state_dict_to_tensors
from basemodels.inr2array import AutoEncoder, PerceiverPooling
from functools import partial
from basemodels.utils.nfn.data_utils import SirenAndOriginalDataset, SirenOriginalAndEmbeddingDataset
from basemodels.nft import TransformerClassifier
from torch.utils._pytree import tree_map
from torch.func import functional_call, vmap, grad
from basemodels.utils.nfn.siren_utils import Siren as TemplateSiren, get_mgrid as nfn_get_mgrid
from attacks.utils import BatchedINRBuilder
from ..gaussian_perturb.make_gaussian_perturbed_samples import assert_within_eps
from torch.amp import autocast
from utils.wandb_manager import WandbManager
from utils.path_config import PathConfig
from .cnn_surrogates import I2ECNN, create_cnn_surrogate
from ..hypernet.train_hypernet.loss_functions import CurriculumClsWeight


def get_v(x):
    '''Generates random tensor of x.shape with elements in the range [-1, 1].'''
    return torch.rand(x.shape, device=x.device) * 2 - 1


# For our surrogate, we will use a simple MLP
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

def cosine_scheduler(optimizer, base_lr, min_lr, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr/base_lr + 0.5*(1-min_lr/base_lr)*(1 + torch.cos(torch.tensor(t*3.1415926535)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: lr_lambda(step))

def perturb_weight(weight, alpha = 0.001) : # lower=-0.001, upper=0.001):
    noise = 2 * alpha * torch.rand_like(weight) - alpha
    return weight + noise

def step(batch,
        celoss,
        surrogate,
        victim,
        # nfnet,
        # clf,
        builder,
        alpha,
        lam_emb,
        lam_der,
        lam_cls,
        if_FD=False,
        device='cuda'):
    inrs, imgs, embs, labels = batch
    device = torch.device("cuda")
    labels = labels.to(device)
    imgs = imgs.to(device)
    embs = embs.to(device)
    inrs = tuple([[i.to(device) for i in inr] for inr in inrs])
    batch_size = labels.shape[0]

    flat_embs = embs.view(batch_size, -1)

    # Determine if using CNN or MLP surrogate
    is_cnn_surrogate = isinstance(surrogate, (I2ECNN,)) or hasattr(surrogate, 'cnn')

    # Always compute flat_x for FD mode (needed for forward-mode AD)
    flat_x = imgs.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)

    # Handle both MLP (flattened input) and CNN (image input) surrogates
    if is_cnn_surrogate:
        # CNN surrogate expects (B, C, H, W) input
        pred_embs = surrogate(imgs)                         # (B, E)
    else:
        # MLP surrogate expects flattened input
        pred_embs = surrogate(flat_x)                       # (B, E)

    loss_emb = (pred_embs - flat_embs).pow(2).mean()

    # Use VictimWrapper's classify_embedding for model-agnostic classification
    y_pred = victim.classify_embedding(pred_embs)
    loss_cls = celoss(y_pred, labels)

    loss = lam_emb * loss_emb + lam_cls * loss_cls

    if if_FD:
        # Weight-space perturbation
        params = WeightSpaceFeatures(*inrs).to(device)
        perturbed_params = params.map(lambda w: perturb_weight(w, alpha=alpha))
        perturbed_params = perturbed_params.to(device) # \theta'

        with torch.no_grad():
            # Use VictimWrapper's encode for model-agnostic encoding
            perturbed_embs = victim.encode(perturbed_params)  # h' (B, E)
            perturbed_imgs_recon = builder.build_img_from_wts_and_bs((perturbed_params.weights, perturbed_params.biases))
            x_p = torch.permute(perturbed_imgs_recon, (0, 3, 1, 2)).to(device) * 2.0 - 1.0 # x'

        delta_x = ((x_p - imgs)/alpha).detach()                        # (B,C,H,W)
        delta_emb = ((perturbed_embs - flat_embs) / alpha).detach()   # (B, E)

        # Forward-mode AD to compute Jacobian-vector product
        with fwAD.dual_level():
            if is_cnn_surrogate:
                # CNN surrogate: use image-shaped input (B, C, H, W)
                dual_input = fwAD.make_dual(imgs, delta_x)
                _, d_hat = fwAD.unpack_dual(surrogate(dual_input))  # (B, E)
            else:
                # MLP surrogate: use flattened input
                flat_delta_x = delta_x.permute(0, 2, 3, 1).contiguous().view(batch_size, -1)
                dual_input = fwAD.make_dual(flat_x, flat_delta_x)
                _, d_hat = fwAD.unpack_dual(surrogate(dual_input))  # (B, E)

        loss_der = (d_hat - delta_emb).pow(2).mean()
        loss = loss + lam_der * loss_der # + lam_cls * loss_cls

    metrics = {
        "loss/total": float(loss.item()),
        "loss/emb": float(loss_emb.item()),
        "loss/cls": float(loss_cls.item()),
        "loss/der": float(loss_der.item()) if if_FD else 0.0,
        "acc/batch": float((y_pred.argmax(dim=1) == labels).float().mean().item()),
    }

    return loss, metrics


def train_surrogate(trainloader,
                    valloader,
                    base_path,
                    surrogate,
                    victim,
                    # nfnet,
                    # clf,
                    builder: BatchedINRBuilder,
                    epochs=100,
                    alpha=0.6/7,
                    lr=5e-4,
                    lam_der=1.0,
                    lam_emb=1.0,
                    lam_cls=1.0,
                    log_image_interval=200,
                    type='FD',
                    device='cuda',
                    wandb_manager: Optional[WandbManager] = None,
                    patience: int = 10,
                    cls_warmup_steps: int = 500,
                    cls_delay_steps: int = 200,
                    ):

    opt = torch.optim.AdamW(surrogate.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    celoss = nn.CrossEntropyLoss()
    global_step = 0
    best_val_accuracy = 0.0
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    surrogate.train()

    # Curriculum learning for cls_weight: delay then ramp up
    cls_scheduler = CurriculumClsWeight(
        target_weight=lam_cls,
        warmup_steps=cls_warmup_steps,
        delay_steps=cls_delay_steps,
    )
    print(f"Curriculum cls_weight: delay={cls_delay_steps}, warmup={cls_warmup_steps}, target={lam_cls}")

    for epoch in range(epochs):
        epoch_loss = 0
        for b_idx, batch in tqdm(enumerate(trainloader)):
            # Get current cls_weight from curriculum scheduler
            current_lam_cls = cls_scheduler.get_weight()

            # Disable autocast - forward-mode AD doesn't work with AMP
            loss, metrics = step(batch=batch,
                                celoss=celoss,
                                surrogate=surrogate,
                                victim=victim,
                                # nfnet=nfnet,
                                # clf=clf,
                                builder=builder,
                                alpha=alpha,
                                lam_emb=lam_emb,
                                lam_der=lam_der,
                                lam_cls=current_lam_cls,
                                if_FD=type=='FD',
                                device=device
                                )

            if loss.item() != loss.item():  # NaN check
                raise ValueError(f"NaN loss encountered during train i2e-{type}.")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # Step the curriculum scheduler
            cls_scheduler.step()

            # wandb scalars
            log_dict = dict(metrics)
            log_dict["fd/alpha"] = float(alpha) if type == 'FD' else None
            log_dict["curriculum/cls_weight"] = current_lam_cls
            if wandb_manager:
                wandb_manager.log(log_dict, step=global_step)

            epoch_loss += float(loss.item())
            batch_loss = float(loss.item())
            # print(f"Batch Loss: total loss={batch_loss:.4f} | emb loss={metrics['loss/emb']:.4f} | der loss={metrics['loss/der']:.4f} | cls loss={metrics['loss/cls']:.4f}", flush=True)
            global_step += 1
        
        print(f"Epoch {epoch} Loss: {epoch_loss:.4f}", flush=True)

        val_accuracy, val_loss = evaluate_surrogate(testloader=valloader, 
                                                    surrogate=surrogate, 
                                                    # nfnet=nfnet,
                                                    # clf=clf, 
                                                    victim=victim,
                                                    builder=builder, 
                                                    alpha=alpha, 
                                                    lam_der=lam_der, 
                                                    lam_cls=lam_cls, 
                                                    device=device)
        if wandb_manager:
            wandb_manager.log({
                "val/accuracy": val_accuracy,
                "val/loss": val_loss,
            }, step=global_step)
        
        if val_accuracy > best_val_accuracy:
            print(f"Best val accuracy updated at epoch {epoch}: {best_val_accuracy:.4f} -> {val_accuracy:.4f} | loss={val_loss:.4f}", flush=True)
            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(surrogate.state_dict(), os.path.join(base_path, "best_surrogate.pt"))
        else:
            epochs_without_improvement += 1
            print(f"No improvement for {epochs_without_improvement} epoch(s) (patience={patience})", flush=True)
            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered at epoch {epoch}. Best val accuracy: {best_val_accuracy:.4f}", flush=True)
                break

    torch.save(surrogate.state_dict(), os.path.join(base_path, f"surrogate_final.pt"))
    return best_val_accuracy, best_val_loss

def evaluate_surrogate(testloader, 
                       surrogate, 
                       victim,
                    #    nfnet, 
                    #    clf, 
                       builder, 
                       alpha, 
                       lam_emb=1.0, 
                       lam_der=1.0, 
                       lam_cls=1.0, 
                       type='FD', 
                       device='cuda'):
    surrogate.eval()
    celoss = nn.CrossEntropyLoss()
    total_loss, total_acc, n_batches = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in tqdm(testloader):
            # Disable autocast - forward-mode AD doesn't work with AMP
            loss, metrics = step(batch=batch,
                                celoss=celoss,
                                surrogate=surrogate,
                                victim=victim,
                                # nfnet=nfnet,
                                # clf=clf,
                                builder=builder,
                                alpha=alpha,
                                lam_emb=lam_emb,
                                lam_der=lam_der,
                                lam_cls=lam_cls,
                                if_FD=type=='FD',
                                device=device
                                )
            total_loss += float(metrics["loss/total"])
            total_acc += float(metrics["acc/batch"])
            n_batches += 1
    n_batches = max(n_batches, 1)
    print(f"Test Loss: total loss={total_loss/n_batches:.4f} | emb loss={metrics['loss/emb']/n_batches:.4f} | der loss={metrics['loss/der']/n_batches:.4f} | cls loss={metrics['loss/cls']/n_batches:.4f}", flush=True)
    print(f"Test Accuracy: {total_acc/n_batches:.4f}", flush=True)
    surrogate.train()
    return total_acc / n_batches, total_loss / n_batches


def main(dataset_name=None,
         type=None,
         surrogate=None,
         victim=None,
         builder=None,
         alpha=0.6/7,
         lr=5e-4,
         lam_der=1.0,
         lam_emb=1.0,
         lam_cls=1.0,
         device='cuda',
         exp_ckpt_path=None,
         epochs=100,
         patience=10,
         wandb_manager: Optional[WandbManager] = None,
         base_path=None,
         **kwargs,
         ):
    # Extract optional INR config from kwargs
    siren_path = kwargs.pop("siren_path", None)
    inr_config = kwargs.pop("inr_config", None)
    inr_hidden_layers = kwargs.pop("inr_hidden_layers", 1)
    inr_hidden_features = kwargs.pop("inr_hidden_features", 32)
    inr_first_omega_0 = kwargs.pop("inr_first_omega_0", 30.0)
    embedding_path = kwargs.pop("embedding_path", None)
    # Validate victim_model - i2e attacks only work with embedding-based architectures
    # supported_victims = ['nft']
    # if victim_model not in supported_victims:
    #     raise ValueError(
    #         f"i2e (image-to-embedding) attacks only support victim_model in {supported_victims}. "
    #         f"Got: {victim_model}. "
    #         f"For {victim_model}, use gaussian, transfer, or i2i attacks instead."
    #     )   
    # exp_ckpt_path = exp_ckpt_path or kwargs.get('exp_ckpt_path', None)
    # base_path = path_config.get_basemodel_dir(model=victim_model, dataset=dataset_name, inr_config=inr_config)

    # eps = 0.3 if dataset_name == "mnist" else 0.03
    # eps_scaled = eps * 2
    # alpha = eps_scaled / 20 if alpha is None else alpha

    # Load dataset config - try INR-config-aware path first, fall back to base
    # cfg_path = path_config.get_hydra_config(
    #     model=victim_model, dataset=dataset_name, subdir="inr2array", inr_config=inr_config
    # )
    # if not os.path.exists(cfg_path):
    #     # Fall back to base model config
    #     cfg_path = path_config.get_hydra_config(
    #         model=victim_model, dataset=dataset_name, subdir="inr2array", inr_config=None
    #     )
    #     base_path = path_config.get_basemodel_dir(model=victim_model, dataset=dataset_name, inr_config=None)
    #     print(f"i2e: Using base config from {cfg_path}")
    # cfg = OmegaConf.load(cfg_path)
    # cfg.dset.embedding_path = os.path.join(base_path, "inr2array/embeddings.pt")
    # cfg.dset._target_ = "basemodels.NFN.data_utils.SirenOriginalAndEmbeddingDataset"

    # Override siren_path if custom path provided (for INR ablation studies)
    if siren_path is None:
        # Use PathConfig to get siren path
        # cfg.dset.siren_path = path_config.get_siren_dir(dataset=dataset_name, inr_config=inr_config)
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

    trainset = SirenOriginalAndEmbeddingDataset(
        siren_path=siren_path,
        siren_prefix=siren_prefix,
        data_path=data_path,
        embedding_path=embedding_path,
        split="train",
        split_points=dataset_split_points,
    )
    valset = SirenOriginalAndEmbeddingDataset(
        siren_path=siren_path,
        siren_prefix=siren_prefix,
        data_path=data_path,
        embedding_path=embedding_path,
        split="val",
        split_points=dataset_split_points,
    )
    testset = SirenOriginalAndEmbeddingDataset(
        siren_path=siren_path,
        siren_prefix=siren_prefix,
        data_path=data_path,
        embedding_path=embedding_path,
        split="test",
        split_points=dataset_split_points,
    )
    trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=4, drop_last=False)
    valloader = DataLoader(valset, batch_size=128, shuffle=False, num_workers=4, drop_last=False)
    testloader = DataLoader(testset, batch_size=128, shuffle=False, num_workers=4, drop_last=False)


    c_out = 3 if dataset_name == "cifar" else 1
    size = 32 if dataset_name == "cifar" else 28

    # Use VictimWrapper's get_embedding_dim() for model-agnostic embedding size
    embedding_dim = victim.get_embedding_dim()
    print(f"Embedding dimension: {embedding_dim}")
    
    surrogate_arch = kwargs.pop("surrogate_arch", 'mlp')
    # Create surrogate based on architecture choice
    if surrogate_arch == 'mlp':
        surrogate = MLP(
            in_features=c_out * size * size,
            out_features=embedding_dim,
            hidden_features=512,
            hidden_layers=3,
        ).cuda()
    elif surrogate_arch.startswith('cnn_'):
        # CNN-based surrogates (>15M params)
        cnn_type = surrogate_arch.replace('cnn_', '')  # 'resnet', 'vgg', 'unet'
        surrogate = I2ECNN(
            in_channels=c_out,
            embed_dim=embedding_dim,
        ).cuda() if cnn_type == 'resnet' else create_cnn_surrogate(
            surrogate_type=cnn_type,
            in_channels=c_out,
            out_features=embedding_dim,
        ).cuda()
    else:
        raise ValueError(f"Unknown surrogate_arch: {surrogate_arch}. "
                        f"Choose from 'mlp', 'cnn_resnet', 'cnn_vgg', 'cnn_unet'")

    print(f"Surrogate architecture: {surrogate_arch}")
    print(f"Surrogate model parameters: {sum(p.numel() for p in surrogate.parameters()) / 1e6:.2f}M")
    
    if not os.path.exists(exp_ckpt_path):
        os.makedirs(exp_ckpt_path, exist_ok=True)

    ckpt_path = os.path.join(exp_ckpt_path, "best_surrogate.pt")
    if os.path.exists(ckpt_path):
        # Check if checkpoint matches current architecture before loading
        ckpt_state = torch.load(ckpt_path, weights_only=False)
        # Check output dimension matches (last layer weight shape)
        # ckpt_out_dim = None
        # for key in reversed(list(ckpt_state.keys())):
        #     if 'weight' in key:
        #         ckpt_out_dim = ckpt_state[key].shape[0]
        #         break

        # if ckpt_out_dim is not None and ckpt_out_dim != embedding_dim:
        #     print(f"WARNING: Checkpoint output dim ({ckpt_out_dim}) != expected ({embedding_dim})")
        #     print(f"Deleting stale checkpoint and retraining...")
        #     os.remove(ckpt_path)
        # else:
        surrogate.load_state_dict(ckpt_state)
        print(f"Loaded surrogate from {exp_ckpt_path}")
        return surrogate
    else:
    # Train new surrogate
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

        best_val_accuracy, best_val_loss = train_surrogate(
            trainloader=trainloader,
            valloader=valloader,
            base_path=exp_ckpt_path,
            surrogate=surrogate,
            victim=victim,
            # nfnet=nfnet,
            # clf=clf,
            builder=builder,
            epochs=epochs,
            alpha=alpha,
            lam_der=lam_der,
            lam_emb=lam_emb,
            lam_cls=lam_cls,
            lr=lr,
            device=device,
            type=type,
            wandb_manager=wandb_manager,
            patience=patience,
        )

        test_accuracy, test_loss = evaluate_surrogate(
            testloader=testloader,
            surrogate=surrogate,
            victim=victim,
            # nfnet=nfnet,
            # clf=clf,
            builder=builder,
            alpha=alpha,
            lam_der=lam_der,
            lam_emb=lam_emb,
            lam_cls=lam_cls,
            device=device,
            type=type,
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
        # except KeyboardInterrupt:
        #     print("Training interrupted by user (KeyboardInterrupt). Cleaning up wandb run...", flush=True)
        # finally:
        #     wandb.finish()

        return surrogate

if __name__ == "__main__":
    # This attack only available for NFT since it is the only model that uses embedding.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="mnist")
    parser.add_argument("--wandb_project", type=str, default="surrogate")
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lam_der", type=float, default=0.01)
    parser.add_argument("--lam_emb", type=float, default=1.0)
    parser.add_argument("--lam_cls", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--type", type=str, default='FD', choices=['FD', 'Naive'])
    parser.add_argument("--exp_ckpt_path", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (epochs without improvement)")
    args = parser.parse_args()

    # Initialize wandb manager for standalone execution
    wandb_manager = WandbManager(enabled=args.wandb)
    if args.wandb:
        run_name = wandb_manager.generate_run_name(
            dataset=args.dataset_name,
            model="nft",
            training_type=f"surrogate_{args.type}",
        )
        wandb_manager.init_run(
            name=run_name,
            group=f"surrogate_{args.type}_{args.dataset_name}",
            tags=wandb_manager.generate_tags(
                dataset=args.dataset_name,
                model="nft",
                training_type=f"surrogate_{args.type}",
            ),
            config=dict(
                dataset=args.dataset_name,
                type=args.type,
                lr=args.lr,
                lam_der=args.lam_der,
                lam_emb=args.lam_emb,
                lam_cls=args.lam_cls,
                alpha=args.alpha,
                epochs=args.epochs,
                patience=args.patience,
            ),
            job_type="training",
        )

    try:
        main(dataset_name=args.dataset_name,
             wandb_project=args.wandb_project,
             lr=args.lr,
             lam_der=args.lam_der,
             lam_emb=args.lam_emb,
             lam_cls=args.lam_cls,
             alpha=args.alpha,
             type=args.type,
             device=device,
             exp_ckpt_path=args.exp_ckpt_path,
             epochs=args.epochs,
             patience=args.patience,
             wandb_manager=wandb_manager,
        )
    finally:
        wandb_manager.finish_run()