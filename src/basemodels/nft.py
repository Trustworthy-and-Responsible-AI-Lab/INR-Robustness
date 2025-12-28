from typing import Any


import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # 또는 ":16:8"

import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import numpy as np
from torch import nn
from torch.utils import data
from tqdm import tqdm, trange
import wandb
from datetime import datetime
from basemodels.utils.nfn.train_utils import get_linear_warmup_with_cos_decay, set_seed
from typing import Optional
from utils.wandb_manager import WandbManager
from utils.config_utils import DictConfig, config_to_dict


class TransformerClassifier(nn.Module):
    def __init__(self, latent_dim=256, n_classes=10, num_blocks=12):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            512, 4, dim_feedforward=2048, dropout=0.1,
            activation="gelu", layer_norm_eps=1e-05,
            batch_first=True, norm_first=True)
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_blocks)
        self.proj = nn.Linear(latent_dim, 512)
        self.pos = nn.Embedding(64, 512)

        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, n_classes)
        )

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        x = self.proj(x)
        x = x + self.pos(torch.arange(0, x.shape[1]).to(x.device))
        x = self.transformer_encoder(x)
        x = x[:, 0, :]
        x = self.classifier(x)
        return x


def load_data(embedding_path):
    emb_data = torch.load(embedding_path, weights_only=False)
    embeddings = emb_data["embeddings"]
    labels = emb_data["labels"]
    split_points = emb_data["split_points"]
    return embeddings, labels, split_points


def make_embeddings(inr2array_cfg):

    if not os.path.exists(os.path.join(inr2array_cfg['inr2array_model_dir'], "embeddings.pt")):
        from basemodels.utils.nfn.nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures
        from basemodels.utils.nfn.data_utils import SirenAndOriginalDataset
        from basemodels.inr2array import AutoEncoder, PerceiverPooling
        from torch.utils.data import DataLoader
        from functools import partial

        # load data
        print('\n\n\n', inr2array_cfg['dset']['siren_path'], inr2array_cfg['dset']['data_path'])
        dset = SirenAndOriginalDataset(inr2array_cfg['dset']['siren_path'], inr2array_cfg['dset']['siren_prefix'], inr2array_cfg['dset']['data_path'])
        loader = DataLoader[Any](dset, batch_size=inr2array_cfg['bs'], shuffle=False, num_workers=8, drop_last=False)

        # load weight features
        spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(loader))[0]).to("cpu"), set_all_dims=True)

        # Create model directly without hydra.utils.instantiate
        model_cfg = dict(inr2array_cfg.get('model', {}))
        # Extract pool_cls from model_cfg (old Hydra format has it nested in model)
        pool_cfg_raw = model_cfg.pop('pool_cls', None) or inr2array_cfg.get('pool_cls', None)
        # Convert to plain dict and remove Hydra-specific keys
        if pool_cfg_raw is not None:
            pool_cfg = dict(pool_cfg_raw) if hasattr(pool_cfg_raw, 'items') else {}
            pool_cfg.pop('_target_', None)
            pool_cfg.pop('_partial_', None)
        else:
            pool_cfg = {}
        model_cfg.pop('_target_', None)
        # Fix config inconsistency: spatial=True requires reduce=False
        if model_cfg.get('spatial', False) and pool_cfg.get('reduce', False):
            pool_cfg['reduce'] = False
        pool_cls = partial(PerceiverPooling, **pool_cfg) if pool_cfg else None
        nfnet = AutoEncoder(model_cfg, spec, dset_data_type=inr2array_cfg['dset']['data_type'], pool_cls=pool_cls).to("cuda")
        nfnet.load_state_dict(torch.load(os.path.join(inr2array_cfg['inr2array_model_dir'], "best_nfnet.pt"), weights_only=False))

        nfnet.eval()
    
        for param in nfnet.parameters():
            param.requires_grad = False

        print("Computing embeddings...")
        embeddings, labels = [], []
        for wts_and_bs, _, label in tqdm(loader):
            params = WeightSpaceFeatures(*wts_and_bs).to("cuda")
            with torch.no_grad():
                embeddings.append(nfnet.encode(params).cpu())
                # embeddings.append(nfnet(params))
                labels.append(label)
        embeddings = torch.cat(embeddings)
        labels = torch.cat(labels)
        torch.save({
            "embeddings": embeddings,
            "labels": labels,
            "split_points": inr2array_cfg['dset']['split_points']
        }, os.path.join(inr2array_cfg['inr2array_model_dir'], "embeddings.pt"))
        split_points = inr2array_cfg['dset']['split_points']
        print("Embeddings saved to", os.path.join(inr2array_cfg['inr2array_model_dir'], "embeddings.pt"))
        
    else:
        print("Embeddings already exists, not doing anything.")
        out_data = torch.load(os.path.join(inr2array_cfg['inr2array_model_dir'], "embeddings.pt"))
        embeddings = out_data["embeddings"]
        labels = out_data["labels"]
        split_points = out_data["split_points"]
    return embeddings, labels, split_points
    
    
def make_dataset(embeddings, labels, split_points):
    # construct tensordataset from embeddings and labels
    dataset = data.TensorDataset(embeddings, labels)
    # split into train/val/test sets.
    val_point, test_point = split_points
    trainset, valset = data.Subset(dataset, range(val_point)), data.Subset(dataset, range(val_point, test_point))
    testset = data.Subset(dataset, range(test_point, len(dataset)))
    trainloader = data.DataLoader(trainset, batch_size=128, shuffle=True, drop_last=True)
    valloader = data.DataLoader(valset, batch_size=128, shuffle=False, drop_last=True)
    testloader = data.DataLoader(testset, batch_size=128, shuffle=False, drop_last=True)
    return trainloader, valloader, testloader


@torch.no_grad()
def evaluate(loader, model):
    state = model.training
    model.eval()
    acc = 0
    for x, y in tqdm(loader, position=2, leave=False):
        x, y = x.cuda(), y.cuda()
        logits = model(x)
        acc += (logits.argmax(dim=-1) == y).float().mean().item()
    model.train(state)
    return acc / len(loader)


def mixup_data(x, y, alpha=1.0, use_cuda=True):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def train_and_evaluate(
    clf, opt, sched,
    trainloader,
    valloader,
    testloader,
    n_epochs=10,
    out_dir="",
    mixup_alpha=0,
):
    loss_fn = nn.CrossEntropyLoss()
    best_val_acc = 0
    best_ckpt_path = os.path.join(out_dir, "best.pt")
    if os.path.exists(best_ckpt_path):
        print("Checkpoint exists. Evaluateing...")
        # clf.load_state_dict(torch.load(best_ckpt_path, weights_only=False))
        # best_val_acc = evaluate(valloader, clf)
        # print(f"Current best val acc: {best_val_acc:.3f}")
    else: 
        outer_pbar = trange(0, n_epochs, position=0)
        global_step = 0
        for epoch_idx in outer_pbar:
            for x, y in tqdm(trainloader, position=1, leave=False):
                opt.zero_grad()
                x, y = x.cuda(), y.cuda()
                x, y_a, y_b, lam = mixup_data(x, y, mixup_alpha)
                logits = clf(x)
                loss = lam * loss_fn(logits, y_a) + (1 - lam) * loss_fn(logits, y_b)
                loss.backward()
                opt.step()
                if sched is not None: sched.step()
                outer_pbar.set_description(f"epoch {epoch_idx} loss: {loss.item():.3f}")
                global_step += 1
                if global_step % 50 == 0:
                    train_acc_a = (logits.detach().argmax(dim=-1).cpu().numpy() == y_a.detach().cpu().numpy()).mean().item()
                    train_acc_b = (logits.detach().argmax(dim=-1).cpu().numpy() == y_b.detach().cpu().numpy()).mean().item()
                    train_acc = lam * train_acc_a + (1 - lam) * train_acc_b
                    if wandb.run:
                        wandb.log({"train/loss": loss.detach().item(), "train/acc": train_acc}, step=global_step)
            # calculate val accuracy
            val_acc = evaluate(valloader, clf)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({"clf":clf.state_dict(), "global_step":global_step}, best_ckpt_path)
            outer_pbar.set_description(f"epoch {epoch_idx} val acc: {val_acc:.3f}")
            if wandb.run:
                wandb.log({"val/acc": val_acc, "val/best_acc": best_val_acc}, step=global_step)
        outer_pbar.close()
    final_train_acc = evaluate(trainloader, clf)
    # load best.pt
    loaded_dict = torch.load(best_ckpt_path, weights_only=False)
    if "clf" in loaded_dict:
        clf.load_state_dict(loaded_dict['clf'])
        global_step = loaded_dict['global_step']
    else:
        clf.load_state_dict(loaded_dict)
        global_step = 0
    test_acc = evaluate(testloader, clf)
    print(f"Test accuracy: {test_acc:.3f}. Final train_acc: {final_train_acc:.3f} | {best_ckpt_path}")
    if wandb.run:
        wandb.log({"final_train/acc": final_train_acc, "test/acc": test_acc}, step=global_step)


# def main(cfg):
def main(cfg: dict, wandb_manager: Optional[WandbManager] = None):


    wandb_id, prev_ckpt = None, None
    # Initialize wandb run
    if wandb_manager.enabled and wandb_manager.current_run is None:
        run_name = wandb_manager.generate_run_name(
            dataset=cfg.data_name,
            model="nft",
            training_type="inr2array",
        )
        wandb_manager.init_run(
            name=run_name,
            group=f"inr2array_{cfg.data_name}",
            tags=wandb_manager.generate_tags(
                dataset=cfg.data_name,
                model="nft",
                training_type="inr2array",
            ),
            config=config_to_dict(cfg),
            run_id=wandb_id,
            resume="must" if wandb_id else None,
            job_type="training",
        )
    # load data
    embeddings, labels, split_points = make_embeddings(cfg['inr2array'])   
    # embeddings, labels, split_points = load_data(cfg.inr2array_model_dir)
    # make dataset
    trainloader, valloader, testloader = make_dataset(embeddings, labels, split_points)
    # make model
    if "pool_cls" in cfg['inr2array'] and "latent_dim" in cfg['inr2array']['pool_cls']:
        latent_dim = cfg['inr2array']['pool_cls']['latent_dim']
    else: 
        latent_dim = 256
    clf = TransformerClassifier(latent_dim=latent_dim).cuda()
    opt = torch.optim.AdamW(clf.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    total_steps = len(trainloader) * cfg['n_epochs']
    sched = get_linear_warmup_with_cos_decay(opt, total_steps=total_steps, warmup_steps=10_000)
    # train
    start_time = datetime.now()
    train_and_evaluate(clf, opt, sched, trainloader, valloader, testloader, n_epochs=cfg['n_epochs'], out_dir=cfg['latent_clf_dir'], mixup_alpha=cfg['alpha'])
    end_time = datetime.now()
    elapsed = end_time - start_time
    print(f"Total training time: {elapsed}")