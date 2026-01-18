'''Some helper functions for PyTorch, including:
    - get_mean_and_std: calculate the mean and std value of dataset.
    - msr_init: net parameter initialization.
    - progress_bar: progress bar mimic xlua.progress.
'''
import os
import sys
import time
import math
from torch.nn.parameter import Parameter
from typing import Any
from torch.nn.parameter import Parameter
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.init as init
from torch.func import functional_call, grad, vmap
import torchvision
import torchvision.transforms as transforms
import torch

from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures, params_to_state_dicts
from basemodels.inr2array import AutoEncoder
from basemodels.utils.nfn.siren_utils import get_mgrid, Siren
from basemodels.utils.nfn.data_utils import state_dict_to_tensors
from basemodels.utils.nfn.train_utils import set_seed
DEFAULT_EPS = {"cifar": 0.03, "mnist": 0.3, "fashion": 0.1}

def wsfeat_to_dws(wsfeat: WeightSpaceFeatures):
    """
    Convert WeightSpaceFeatures to DWS format.

    WeightSpaceFeatures stores weights as (batch, 1, out_features, in_features)
    DWS expects weights as (batch, in_features, out_features, 1) - transposed + feature dim

    WeightSpaceFeatures stores biases as (batch, 1, out_features)
    DWS expects biases as (batch, out_features, 1) - with feature dim

    Args:
        wsfeat: WeightSpaceFeatures object

    Returns:
        Tuple of (weights, biases) in DWS format
    """
    # Weights: (batch, 1, out, in) -> squeeze -> (batch, out, in) -> transpose -> (batch, in, out) -> unsqueeze -> (batch, in, out, 1)
    weights = tuple(
        w.squeeze(1).transpose(1, 2).unsqueeze(-1) for w in wsfeat.weights
    )
    # Biases: (batch, 1, out) -> squeeze -> (batch, out) -> unsqueeze -> (batch, out, 1)
    biases = tuple(
        b.squeeze(1).unsqueeze(-1) for b in wsfeat.biases
    )
    return weights, biases


def dws_to_wsfeat(weights, biases):
    """
    Convert DWS format back to WeightSpaceFeatures.

    DWS weights: (batch, in_features, out_features, 1)
    WeightSpaceFeatures weights: (batch, 1, out_features, in_features)

    DWS biases: (batch, out_features, 1)
    WeightSpaceFeatures biases: (batch, 1, out_features)

    Args:
        weights: Tuple of weight tensors in DWS format
        biases: Tuple of bias tensors in DWS format

    Returns:
        WeightSpaceFeatures object
    """
    # Weights: (batch, in, out, 1) -> squeeze -> (batch, in, out) -> transpose -> (batch, out, in) -> unsqueeze -> (batch, 1, out, in)
    wsfeat_weights = tuple(
        w.squeeze(-1).transpose(1, 2).unsqueeze(1) for w in weights
    )
    # Biases: (batch, out, 1) -> squeeze -> (batch, out) -> unsqueeze -> (batch, 1, out)
    wsfeat_biases = tuple(
        b.squeeze(-1).unsqueeze(1) for b in biases
    )
    return WeightSpaceFeatures(wsfeat_weights, wsfeat_biases)


class BatchedINRBuilder:
    def __init__(self, 
                 sidelen, 
                 hidden_features=32, 
                 hidden_layers=1, 
                 first_omega_0=30.,
                 hidden_omega_0=30.,
                 c_out=1, 
                 steps=5000, 
                 lr=5e-4, 
                 amp=True, 
                 device=None):
        
        set_seed(42)
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.first_omega_0 = first_omega_0
        self.hidden_omega_0 = hidden_omega_0
        
        self.steps = steps
        self.c_out = c_out
        self.lr = lr
        self.amp = amp
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.sidelen = sidelen
        # self.batch_size = batch_size

    @staticmethod
    def _extract_params_buffers(model: nn.Module):
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        return params, buffers

    @staticmethod
    def _stack_param_dicts(param_dicts):
        keys = param_dicts[0].keys()
        return {k: torch.stack([p[k] for p in param_dicts], dim=0) for k in keys}

    @staticmethod
    def _single_forward(model, params, buffers, coords):
        return functional_call(model, (params, buffers), (coords,))[0]

    @staticmethod
    def _single_loss(model, params, buffers, coords, target):
        pred = BatchedINRBuilder._single_forward(model, params, buffers, coords)
        H, W, C = target.shape
        pred = pred.reshape(H, W, C)
        return torch.nn.functional.mse_loss(pred, target)

    @staticmethod
    def _build_batched_loss_and_grad(model):
        g = grad(BatchedINRBuilder._single_loss, argnums=1)
        batched_grad_fn = vmap(g, in_dims=(None, 0, None, None, 0))
        batched_loss_fn = vmap(BatchedINRBuilder._single_loss, in_dims=(None, 0, None, None, 0))
        return batched_loss_fn, batched_grad_fn

    @staticmethod
    @torch.no_grad()
    def _adam_init_state(batched_params):
        m = {k: torch.zeros_like(v) for k, v in batched_params.items()}
        v = {k: torch.zeros_like(v) for k, v in batched_params.items()}
        return {"m": m, "v": v, "t": 0}

    @staticmethod
    @torch.no_grad()
    def _adam_update_batched(batched_params, batched_grads, state, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        state["t"] += 1
        t = state["t"]
        m, v = state["m"], state["v"]

        new_m = {k: beta1 * m[k] + (1.0 - beta1) * batched_grads[k].to(batched_params[k].dtype) for k in batched_params.keys()}
        new_v = {k: beta2 * v[k] + (1.0 - beta2) * (batched_grads[k].to(batched_params[k].dtype) ** 2) for k in batched_params.keys()}

        bias_c1 = 1.0 - (beta1 ** t)
        bias_c2 = 1.0 - (beta2 ** t)
        m_hat = {k: new_m[k] / bias_c1 for k in batched_params.keys()}
        v_hat = {k: new_v[k] / bias_c2 for k in batched_params.keys()}

        new_params = {k: batched_params[k] - lr * (m_hat[k] / (v_hat[k].sqrt() + eps)) for k in batched_params.keys()}

        state["m"], state["v"] = new_m, new_v
        return new_params, state

    def build_wts_and_bs_from_img(self, img_tensor):
        """
        img_tensor: [B, C, H, W] in [-1, 1]
        Returns batched_params_dict
        """
        total_start = time.time()
        device = self.device
        batch_size, c_in, h, w = img_tensor.shape
        print(f"[Refit] Starting INR refit for batch of {batch_size} images, shape={img_tensor.shape}, steps={self.steps}")

        # Sanity checks
        if h != w:
            raise ValueError(f"Expected square images, got H={h}, W={w}")
        if c_in != self.c_out:
            # Allow mismatch but warn; we will use input channels as out_features for Siren
            pass
        sidelen = h

        init_start = time.time()
        targets_batched = img_tensor.permute(0, 2, 3, 1).contiguous().to(device) # Convert BCHW → BHWC
        coords_shared = get_mgrid(sidelen, 2).to(device)

        model_template: Siren = Siren(
            in_features=2,
            out_features=self.c_out,
            hidden_features=self.hidden_features,
            hidden_layers=self.hidden_layers,
            outermost_linear=True,
            first_omega_0=self.first_omega_0,
            hidden_omega_0=self.hidden_omega_0
        ).to(device)

        base_params, buffers = self._extract_params_buffers(model_template)

        param_dicts = []
        for _ in range(batch_size):
            copy_params = {k: v.detach().clone().requires_grad_(True) for k, v in base_params.items()}
            param_dicts.append(copy_params)
        batched_params = self._stack_param_dicts(param_dicts)

        _, batched_grad_fn = self._build_batched_loss_and_grad(model_template)
        adam_state = self._adam_init_state(batched_params)
        init_time = time.time() - init_start
        print(f"[Refit] Initialization complete: {init_time:.3f}s")

        # Optimization loop with progress logging
        opt_start = time.time()
        log_interval = max(1, self.steps // 10)  # Log ~10 times during optimization
        for step in range(self.steps):
            if self.amp and self.device == 'cuda':
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    grads = batched_grad_fn(model_template, batched_params, buffers, coords_shared, targets_batched)
            else:
                grads = batched_grad_fn(model_template, batched_params, buffers, coords_shared, targets_batched)
            with torch.no_grad():
                batched_params, adam_state = self._adam_update_batched(batched_params, grads, adam_state, self.lr)

            # Log progress at intervals
            if (step + 1) % log_interval == 0 or step == 0:
                elapsed = time.time() - opt_start
                steps_per_sec = (step + 1) / elapsed
                remaining = (self.steps - step - 1) / steps_per_sec if steps_per_sec > 0 else 0
                print(f"[Refit] Step {step+1}/{self.steps} ({100*(step+1)/self.steps:.0f}%) - "
                      f"{elapsed:.1f}s elapsed, {steps_per_sec:.1f} steps/s, ~{remaining:.1f}s remaining")

        opt_time = time.time() - opt_start
        print(f"[Refit] Optimization complete: {opt_time:.3f}s ({self.steps/opt_time:.1f} steps/s)")

        # Finalization
        final_start = time.time()
        state_dicts = [{k: v[i].detach().clone() for k, v in batched_params.items()} for i in range(batch_size)]
        wts_and_bs = []
        for sd in state_dicts:
            weights, biases = state_dict_to_tensors(sd)
            wts_and_bs.append((weights, biases))
        wts_and_bs = torch.utils.data.default_collate(wts_and_bs)
        final_time = time.time() - final_start

        total_time = time.time() - total_start
        print(f"[Refit] Finalization: {final_time:.3f}s")
        print(f"[Refit] Total refit time: {total_time:.3f}s ({total_time/batch_size:.3f}s/image)")
        print(f"[Refit] Breakdown: init={init_time:.3f}s, opt={opt_time:.3f}s ({100*opt_time/total_time:.1f}%), final={final_time:.3f}s")

        return wts_and_bs, state_dicts


    @torch.no_grad()    
    def return_img(self, params_like, buffers=None):

        model_template: Siren = Siren(
            in_features=2,
            out_features=self.c_out,
            hidden_features=self.hidden_features,
            hidden_layers=self.hidden_layers,
            outermost_linear=True,
            first_omega_0=30.,
            hidden_omega_0=30.
        ).to(self.device)

        coords_shared = get_mgrid(self.sidelen, 2).to(self.device)
        # Build buffers from template
        _, tmpl_buffers = self._extract_params_buffers(model_template)
        # Accept either stacked param dict or list of per-sample dicts
        if isinstance(params_like, dict):
            batched_params = params_like
        elif isinstance(params_like, (list, tuple)):
            batched_params = self._stack_param_dicts(list(params_like))
        else:
            raise TypeError("params_like must be a batched param dict or list of state dicts")
        preds_batched = vmap(self._single_forward, in_dims=(None, 0, None, None))(model_template, batched_params, tmpl_buffers, coords_shared)
        preds_batched = torch.permute(preds_batched.view(-1, self.c_out, self.sidelen, self.sidelen), (0, 2, 3, 1)).to(self.device, non_blocking=True)  # (B,N,3)
        pred_img = preds_batched.detach().cpu()
        pred_img = (pred_img + 1.0) / 2.0
        pred_img = pred_img.clamp(0, 1).numpy()
        return pred_img

    @torch.no_grad()    
    def visualize_reconstruction(self, params_like, x, x_adv, buffers=None, title="reconstruction"):

        model_template: Siren = Siren(
            in_features=2,
            out_features=self.c_out,
            hidden_features=self.hidden_features,
            hidden_layers=self.hidden_layers,
            outermost_linear=True,
            first_omega_0=30.,
            hidden_omega_0=30.
        ).to(self.device)

        coords_shared = get_mgrid(self.sidelen, 2).to(self.device)
        # targets_batched = targets_batched.view(-1, self.sidelen, self.sidelen, self.c_out).to(self.device)
        x = torch.permute(x, (0, 2, 3, 1)).to(self.device, non_blocking=True)  # (B,N,3)
        x_adv = torch.permute(x_adv, (0, 2, 3, 1)).to(self.device, non_blocking=True)  # (B,N,3)
        # Build buffers from template
        _, tmpl_buffers = self._extract_params_buffers(model_template)
        # Accept either stacked param dict or list of per-sample dicts
        if isinstance(params_like, dict):
            batched_params = params_like
        elif isinstance(params_like, (list, tuple)):
            batched_params = self._stack_param_dicts(list(params_like))
        else:
            raise TypeError("params_like must be a batched param dict or list of state dicts")
        preds_batched = vmap(self._single_forward, in_dims=(None, 0, None, None))(model_template, batched_params, tmpl_buffers, coords_shared)
        preds_batched = torch.permute(preds_batched.view(-1, self.c_out, self.sidelen, self.sidelen), (0, 2, 3, 1)).to(self.device, non_blocking=True)  # (B,N,3)
        os.makedirs("plots", exist_ok=True)
        num_show = min(4, preds_batched.shape[0])
        fig, axes = plt.subplots(num_show, 3, figsize=(6, 3 * num_show))
        if num_show == 1:
            axes = np.array([axes])
        for i in range(num_show):
            # Compute MSE on original scale [-1, 1]
            mse_val = torch.mean((preds_batched[i] - x_adv[i]) ** 2).item()

            pred_img = preds_batched[i].detach().cpu()
            x_adv_img = x_adv[i].detach().cpu()
            x_img = x[i].detach().cpu()

            pred_img = (pred_img + 1.0) / 2.0
            x_adv_img = (x_adv_img + 1.0) / 2.0
            x_img = (x_img + 1.0) / 2.0

            pred_img = pred_img.clamp(0, 1).numpy()
            x_adv_img = x_adv_img.clamp(0, 1).numpy()
            x_img = x_img.clamp(0, 1).numpy()
            # if self.c_out == 1:
            #     axes[i, 0].imshow(pred_img[..., 0])
            #     axes[i, 1].imshow(tgt_img[..., 0])
            # elif self.c_out == 3:
            axes[i, 0].imshow(pred_img)
            axes[i, 1].imshow(x_adv_img)
            axes[i, 2].imshow(x_img)
            # else:
            #     raise ValueError(f"Unsupported number of channels: {self.c_out}")
            axes[i, 0].set_title(f"Recon (MSE={mse_val:.4f})")
            axes[i, 1].set_title("Perturbed")
            axes[i, 2].set_title("Original")
            axes[i, 0].axis("off"), axes[i, 1].axis("off"), axes[i, 2].axis("off")
        plt.tight_layout()
        # os.makedirs(f"plots/{title}", exist_ok=True)
        plt.savefig(f"plots/{title}_plt.png")
        plt.close(fig)


    @staticmethod
    def build_embeddings_from_state_dicts(state_dicts, nfnet: AutoEncoder):
        batch_size = len(state_dicts)
        wts_and_bs = [state_dict_to_tensors(sd) for sd in state_dicts]
        wts_and_bs = torch.utils.data.default_collate(wts_and_bs)
        wsfeat = WeightSpaceFeatures(*wts_and_bs)
        with torch.no_grad():
            emb = nfnet.encode(wsfeat)
        # emb = emb.view(batch_size, -1)
        return emb


    def build_embeddings_from_wts_and_bs(self, wts_and_bs, nfnet: AutoEncoder, if_wsfeat: bool = False):
        # wts_and_bs = torch.utils.data.default_collate(wts_and_bs)
        if if_wsfeat:
            wsfeat = wts_and_bs
        else:
            wsfeat = WeightSpaceFeatures(*wts_and_bs).to(self.device)
        with torch.no_grad():
            emb = nfnet.encode(wsfeat)
        # emb = emb.view(self.batch_size, -1)
        return emb

    def build_img_from_wts_and_bs(self, wts_and_bs, if_wsfeat: bool = False, requires_grad: bool = False):
        if if_wsfeat:
            wsfeat = wts_and_bs
        else:
            wsfeat = WeightSpaceFeatures(*wts_and_bs).to(self.device)
        coords_shared = get_mgrid(self.sidelen, 2).to(self.device)

        # Create a single template model for functional_call
        model_template: Siren = Siren(
            in_features=2,
            out_features=self.c_out,
            hidden_features=self.hidden_features,
            hidden_layers=self.hidden_layers,
            outermost_linear=True,
            first_omega_0=30.,
            hidden_omega_0=30.
        ).to(self.device)

        keys = list(dict(model_template.named_parameters()).keys())
        state_dicts = params_to_state_dicts(keys, wsfeat)
        imgs = []
        for sd in state_dicts:
            if requires_grad:
                # Use functional_call to preserve gradient flow
                img = functional_call(model_template, sd, (coords_shared,))[0]
                imgs.append(img)
            else:
                with torch.no_grad():
                    img = functional_call(model_template, sd, (coords_shared,))[0]
                    imgs.append(img.detach().clone())

        imgs = torch.cat(imgs, dim=0)
        imgs = imgs.view(-1, self.sidelen, self.sidelen, self.c_out)
        imgs = (imgs + 1) / 2
        # imgs = torch.permute(imgs, (0, 3, 1, 2))  # CWH

        return imgs


    def build_embeddings(self, img_tensor, nfnet: AutoEncoder):
        wts_and_bs, _ = self.build_wts_and_bs_from_img(img_tensor)
        embeddings = self.build_embeddings_from_wts_and_bs(wts_and_bs, nfnet=nfnet)
        return embeddings



def infer_eps_linf(x, x_adv, input_scale='-1,1'):
    if isinstance(x, torch.Tensor):
        X = x.clone().detach().float()
        XA = x_adv.clone().detach().float()
    else:
        X = torch.tensor(x).float()
        XA = torch.tensor(x_adv).float()

    if X.dim() == 3:  # (C,H,W)
        X = X.unsqueeze(0); XA = XA.unsqueeze(0)
    elif X.dim() == 2:  # (H,W)
        X = X.unsqueeze(0).unsqueeze(0); XA = XA.unsqueeze(0).unsqueeze(0)

    if input_scale == '-1,1':
        X = (X + 1) / 2.0
        XA = (XA + 1) / 2.0
    elif input_scale != '0-1':
        raise ValueError("input_scale must be '0-1' or '-1,1'.")

    delta = (XA - X).abs().view(X.size(0), -1)   # (B, d)
    eps_linf_per_sample = delta.max(dim=1)[0]    # (B,)
    eps_l2_per_sample = delta.norm(p=2, dim=1)   # (B,)

    eps_linf_max = eps_linf_per_sample.max().item()
    eps_linf_mean = eps_linf_per_sample.mean().item()

    return {
        'eps_linf_max_0_1': eps_linf_max,
        'eps_linf_mean_0_1': eps_linf_mean,
        'eps_linf_max_pixels': eps_linf_max * 255.0,
        'eps_l2_max': eps_l2_per_sample.max().item(),
        'eps_l2_mean': eps_l2_per_sample.mean().item(),
        'eps_l2_max_pixels': eps_l2_per_sample.max().item() * 255.0,
    }





def compute_perturbation_stats(x_nat, x_adv):
    assert x_nat.shape == x_adv.shape
    device = x_nat.device

    # delta
    delta = (x_adv - x_nat).detach().contiguous()

    # per-sample Linf, L2, and L1
    B = delta.shape[0]
    delta_flat = delta.view(B, -1)
    linf = delta_flat.abs().max(dim=1)[0]            # (B,)
    l2 = torch.norm(delta_flat, p=2, dim=1)          # (B,)
    l1 = torch.norm(delta_flat, p=1, dim=1)          # (B,)

    # basic stats
    stats = {
        'linf_max': float(linf.max().cpu().item()),
        'linf_mean': float(linf.mean().cpu().item()),
        'linf_median': float(linf.median().cpu().item()),
        'linf_std': float(linf.std().cpu().item()),
        'l2_max': float(l2.max().cpu().item()),
        'l2_mean': float(l2.mean().cpu().item()),
        'l2_median': float(l2.median().cpu().item()),
        'l2_std': float(l2.std().cpu().item()),
        'l1_max': float(l1.max().cpu().item()),
        'l1_mean': float(l1.mean().cpu().item()),
        'l1_median': float(l1.median().cpu().item()),
        'l1_std': float(l1.std().cpu().item()),
        'num_samples': int(B),
    }

    # return raw arrays too (cpu numpy) for hist/plots if needed
    arrays = {
        'linf': linf.cpu().numpy(),
        'l2': l2.cpu().numpy(),
        'l1': l1.cpu().numpy(),
        'delta': delta.cpu().numpy(),
    }

    return stats, arrays


def assert_within_eps(x_nat, x_adv, eps, norm='linf', tol=1e-6, raise_err=False):
    stats, arrays = compute_perturbation_stats(x_nat, x_adv)
    linf_arr = arrays['linf']
    l2_arr = arrays['l2']
    l1_arr = arrays['l1']

    if norm == 'linf':
        violations = (linf_arr > (eps + tol))
        num_viol = int(violations.sum())
        ok = (num_viol == 0)
        report = {
            'ok': ok,
            'num_violations': num_viol,
            'violation_ratio': float(num_viol / stats['num_samples']),
            'max_linf': stats['linf_max'],
            'eps': eps
        }
    elif norm == 'l2':
        violations = (l2_arr > (eps + tol))
        num_viol = int(violations.sum())
        ok = (num_viol == 0)
        report = {
            'ok': ok,
            'num_violations': num_viol,
            'violation_ratio': float(num_viol / stats['num_samples']),
            'max_l2': stats['l2_max'],
            'max_linf': stats['linf_max'],
            'eps': eps
        }
    elif norm == 'l1':
        violations = (l1_arr > (eps + tol))
        num_viol = int(violations.sum())
        ok = (num_viol == 0)
        report = {
            'ok': ok,
            'num_violations': num_viol,
            'violation_ratio': float(num_viol / stats['num_samples']),
            'max_l1': stats['l1_max'],
            'max_linf': stats['linf_max'],
            'eps': eps
        }
    else:
        raise ValueError("norm must be 'linf', 'l2', or 'l1'")

    if raise_err and not report['ok']:
        raise AssertionError(f"Perturbation exceeds {norm} eps: {report}")

    return report, stats, arrays




DATA_MAP = {
    "cifar": torchvision.datasets.CIFAR10,
    "fashion": torchvision.datasets.FashionMNIST,
    "mnist": torchvision.datasets.MNIST,
}

def load_data(dname, data_path=None):
    DEF_TFM = transforms.Compose([transforms.ToTensor(), transforms.Normalize(torch.Tensor([0.5]), torch.Tensor([0.5]))])
    
    trainset = DATA_MAP[dname](root=data_path, train=True, download=True, transform=DEF_TFM)
    testset = DATA_MAP[dname](root=data_path, train=False, download=True, transform=DEF_TFM)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=512, shuffle=False, num_workers=2)
    return trainloader, testloader


def get_mean_and_std(dataset):
    '''Compute the mean and std value of dataset.'''
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2)
    mean = torch.zeros(3)
    std = torch.zeros(3)
    print('==> Computing mean and std..')
    for inputs, targets in dataloader:
        for i in range(3):
            mean[i] += inputs[:,i,:,:].mean()
            std[i] += inputs[:,i,:,:].std()
    mean.div_(len(dataset))
    std.div_(len(dataset))
    return mean, std

def init_params(net):
    '''Init layer parameters.'''
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            init.kaiming_normal(m.weight, mode='fan_out')
            if m.bias:
                init.constant(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            init.constant(m.weight, 1)
            init.constant(m.bias, 0)
        elif isinstance(m, nn.Linear):
            init.normal(m.weight, std=1e-3)
            if m.bias:
                init.constant(m.bias, 0)


# _, term_width = os.popen('stty size', 'r').read().split()
# term_width = int(term_width)

TOTAL_BAR_LENGTH = 65.
last_time = time.time()
begin_time = last_time

def progress_bar(current, total, msg=None):
    global last_time, begin_time
    if current == 0:
        begin_time = time.time()  # Reset for new bar.

    cur_len = int(TOTAL_BAR_LENGTH*current/total)
    rest_len = int(TOTAL_BAR_LENGTH - cur_len) - 1

    sys.stdout.write(' [')
    for i in range(cur_len):
        sys.stdout.write('=')
    sys.stdout.write('>')
    for i in range(rest_len):
        sys.stdout.write('.')
    sys.stdout.write(']')

    cur_time = time.time()
    step_time = cur_time - last_time
    last_time = cur_time
    tot_time = cur_time - begin_time

    L = []
    L.append('  Step: %s' % format_time(step_time))
    L.append(' | Tot: %s' % format_time(tot_time))
    if msg:
        L.append(' | ' + msg)

    msg = ''.join(L)
    sys.stdout.write(msg)
    for i in range(term_width-int(TOTAL_BAR_LENGTH)-len(msg)-3):
        sys.stdout.write(' ')

    # Go back to the center of the bar.
    for i in range(term_width-int(TOTAL_BAR_LENGTH/2)+2):
        sys.stdout.write('\b')
    sys.stdout.write(' %d/%d ' % (current+1, total))

    if current < total-1:
        sys.stdout.write('\r')
    else:
        sys.stdout.write('\n')
    sys.stdout.flush()

def format_time(seconds):
    days = int(seconds / 3600/24)
    seconds = seconds - days*3600*24
    hours = int(seconds / 3600)
    seconds = seconds - hours*3600
    minutes = int(seconds / 60)
    seconds = seconds - minutes*60
    secondsf = int(seconds)
    seconds = seconds - secondsf
    millis = int(seconds*1000)

    f = ''
    i = 1
    if days > 0:
        f += str(days) + 'D'
        i += 1
    if hours > 0 and i <= 2:
        f += str(hours) + 'h'
        i += 1
    if minutes > 0 and i <= 2:
        f += str(minutes) + 'm'
        i += 1
    if secondsf > 0 and i <= 2:
        f += str(secondsf) + 's'
        i += 1
    if millis > 0 and i <= 2:
        f += str(millis) + 'ms'
        i += 1
    if f == '':
        f = '0ms'
    return f
