import os
import sys
import argparse
import random

import torch
from torch import nn
from tqdm import tqdm
from torch.utils._pytree import tree_map
from torch.func import functional_call, vmap, grad
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.datasets import MNIST, FashionMNIST, CIFAR10
from torchvision import transforms
from siren_utils import Siren, get_mgrid
from matplotlib import pyplot as plt

from basemodels.utils.dws.nn.inr import INR


class INRWrapper(nn.Module):
    """Wraps the DWS INR to match Siren's forward signature: returns (output, coords)."""
    def __init__(self, inr_model):
        super().__init__()
        self.inr = inr_model

    def forward(self, coords):
        return self.inr(coords), coords

# ----------------
# Distributed init
# ----------------
def setup_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return rank, world_size, local_rank, device

# -------------
# PyTree utils
# -------------
def extract_params_buffers(model: torch.nn.Module):
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    return params, buffers

def stack_param_dicts(param_dicts):
    keys = param_dicts[0].keys()
    return {k: torch.stack([p[k] for p in param_dicts], dim=0) for k in keys}

def tree_apply2(f, *trees):
    return tree_map(lambda *vals: f(*vals), *trees)

# ---------------------------
# single forward / single loss
# ---------------------------
def single_forward(model, params, buffers, coords):  # coords: (N,2)
    return functional_call(model, (params, buffers), (coords,))[0]


def single_loss(model, params, buffers, coords, target):  # target: (N,3)
    pred = single_forward(model, params, buffers, coords)
    H, W, C = target.shape
    pred = pred.reshape(H, W, C)
    return torch.nn.functional.mse_loss(pred, target)


def build_batched_loss_and_grad(model):
    g = grad(single_loss, argnums=1)  # grads w.r.t. params
    batched_grad_fn = vmap(g, in_dims=(None, 0, None, None, 0))
    batched_loss_fn = vmap(single_loss, in_dims=(None, 0, None, None, 0))
    return batched_loss_fn, batched_grad_fn
    

def build_batched_data(model, params, buffers, coords_batched, shape):
    f = vmap(single_forward, in_dims=(None, 0, None, None))
    preds = f(model, params, buffers, coords_batched)
    return preds.reshape(-1, *shape)

@torch.no_grad()
def sgd_update_batched(batched_params, batched_grads, lr):
    return tree_apply2(lambda p, g: p - lr * g, batched_params, batched_grads)

# -----------------------------
# Batched Adam for per-sample params
# -----------------------------
@torch.no_grad()
def adam_init_state(batched_params):
    m = {k: torch.zeros_like(v) for k, v in batched_params.items()}
    v = {k: torch.zeros_like(v) for k, v in batched_params.items()}
    return {"m": m, "v": v, "t": 0}

@torch.no_grad()
def adam_update_batched(batched_params, batched_grads, state, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    state["t"] += 1
    t = state["t"]
    m, v = state["m"], state["v"]

    # Update moments
    new_m = {k: beta1 * m[k] + (1.0 - beta1) * batched_grads[k].to(batched_params[k].dtype) for k in batched_params.keys()}
    new_v = {k: beta2 * v[k] + (1.0 - beta2) * (batched_grads[k].to(batched_params[k].dtype) ** 2) for k in batched_params.keys()}

    # Bias correction
    bias_c1 = 1.0 - (beta1 ** t)
    bias_c2 = 1.0 - (beta2 ** t)
    m_hat = {k: new_m[k] / bias_c1 for k in batched_params.keys()}
    v_hat = {k: new_v[k] / bias_c2 for k in batched_params.keys()}

    # Param update
    new_params = {k: batched_params[k] - lr * (m_hat[k] / (v_hat[k].sqrt() + eps)) for k in batched_params.keys()}

    # Writeback state
    state["m"], state["v"] = new_m, new_v
    return new_params, state


def laplace(y, x):
    grad = gradient(y, x)
    return divergence(grad, x)

def divergence(y, x):
    div = 0.
    for i in range(y.shape[-1]):
        div += torch.autograd.grad(y[..., i], x, torch.ones_like(y[..., i]), create_graph=True)[0][..., i:i+1]
    return div

def gradient(y, x, grad_outputs=None):
    if grad_outputs is None:
        grad_outputs = torch.ones_like(y)
    grad = torch.autograd.grad(y, [x], grad_outputs=grad_outputs, create_graph=True)[0]
    return grad


# =========================================================
# Initialization strategies
# =========================================================

def create_fresh_model(in_features, out_features, hidden_features, hidden_layers,
                       first_omega_0, hidden_omega_0, device):
    """Create a new Siren model with fresh random init."""
    return Siren(
        in_features=in_features,
        out_features=out_features,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        outermost_linear=True,
        first_omega_0=first_omega_0,
        hidden_omega_0=hidden_omega_0,
    ).to(device)


def create_fresh_inr_model(in_features, out_features, up_scale, hidden_layers,
                           pe_features, fix_pe, device):
    # INR n_layers = first_layer + hidden_layers + output_layer
    n_layers = hidden_layers + 2
    inr = INR(
        in_dim=in_features,
        n_layers=n_layers,
        up_scale=up_scale,
        out_channels=out_features,
        pe_features=pe_features,
        fix_pe=fix_pe,
    )
    return INRWrapper(inr).to(device)


def get_init_params(model):
    """Extract detached parameter dict from model."""
    return {k: v.detach().clone() for k, v in dict(model.named_parameters()).items()}


def save_init(init_params, path):
    """Save an initialization to disk."""
    torch.save(init_params, path)
    print(f"  [init] saved: {path}")


def load_init(path, device):
    """Load an initialization from disk."""
    return {k: v.to(device) for k, v in torch.load(path, map_location=device, weights_only=True).items()}


def prepare_batched_params_shared(base_params, B):
    """Option 1 (shared_init): all samples share the same init."""
    param_dicts = []
    for _ in range(B):
        copy_params = {k: v.detach().clone().requires_grad_(True) for k, v in base_params.items()}
        param_dicts.append(copy_params)
    return stack_param_dicts(param_dicts)


def prepare_batched_params_pool(init_pool, B):
    """Option 2 (init_pool): each sample picks a random init from the pool.
    Returns (batched_params, init_indices) where init_indices[i] = which pool idx sample i used."""
    init_indices = [random.randint(0, len(init_pool) - 1) for _ in range(B)]
    param_dicts = []
    for idx in init_indices:
        copy_params = {k: v.detach().clone().requires_grad_(True) for k, v in init_pool[idx].items()}
        param_dicts.append(copy_params)
    return stack_param_dicts(param_dicts), init_indices


def prepare_batched_params_random(model_factory, B, device):
    """Option 3 (random_init): each sample gets a completely independent random init.
    Returns (batched_params, list of init param dicts for saving)."""
    param_dicts = []
    init_params_list = []
    for _ in range(B):
        fresh_model = model_factory()
        init_p = get_init_params(fresh_model)
        init_params_list.append(init_p)
        copy_params = {k: v.detach().clone().requires_grad_(True) for k, v in init_p.items()}
        param_dicts.append(copy_params)
    return stack_param_dicts(param_dicts), init_params_list


# =========================================================
# Training
# =========================================================

def train_inr_batched_rank(
    plot_name: str,
    model_template: torch.nn.Module,
    coords_batched,      # (N,2) 
    targets_batched,     # (B,H,W,C)
    batched_params,      # pre-built batched params (init already decided)
    steps=5000,
    lr=5e-5,
    amp=True,
    val=False,
    save_plot=False
):
    device = targets_batched.device
    model = model_template.to(device) 
    _, buffers = extract_params_buffers(model)

    batched_loss_fn, batched_grad_fn = build_batched_loss_and_grad(model)

    # Initialize Adam state per batch
    adam_state = adam_init_state(batched_params)

    for t in range(steps):
        if amp:
            with torch.amp.autocast('cuda', dtype=torch.float16):
                grads = batched_grad_fn(model, batched_params, buffers, coords_batched, targets_batched)
        else:
            grads = batched_grad_fn(model, batched_params, buffers, coords_batched, targets_batched)

        with torch.no_grad():
            batched_params, adam_state = adam_update_batched(batched_params, grads, adam_state, lr)

            if val and (t + 1) % 1000 == 0:
                losses = batched_loss_fn(model, batched_params, buffers, coords_batched, targets_batched)
                print(f"[local step {t+1}] mean loss: {losses.mean().item():.6f}")

            if save_plot and (t + 1) % 1000 == 0:
                sample_imgs = build_batched_data(model, batched_params, buffers, coords_batched, targets_batched.shape)

                fig, axes = plt.subplots(1,2, figsize=(12,4))
                axes[0].imshow(((sample_imgs[0][0]+1)/2).cpu().detach().numpy())
                axes[1].imshow(((targets_batched[0]+1)/2).cpu().detach().numpy() )
                plt.savefig(f"{plot_name}_step{t+1}.png")
                plt.close()

    return batched_params, buffers


# -------------------------
# MAIN
# -------------------------
DATA_MAP = {"mnist": MNIST, "fashion": FashionMNIST, "cifar": CIFAR10}

def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(args)

    # --- Determine init_mode and siren_prefix ---
    init_mode = args.init_mode
    model_arch = args.model_arch
    args.siren_prefix = init_mode  # auto-set: shared_init / init_pool / random_init
    print(f"[model_arch] {model_arch}, [init_mode] {init_mode}, [siren_prefix] {args.siren_prefix}")
    if init_mode == "init_pool":
        assert args.num_inits > 1, "init_pool mode requires --num_inits > 1"
        print(f"[init_pool] pool size = {args.num_inits}")

    DEF_TFM = transforms.Compose([transforms.ToTensor(), transforms.Normalize(torch.Tensor([0.5]), torch.Tensor([0.5]))])
    trainset = DATA_MAP[args.dataset_name](args.data_path, transform=DEF_TFM, train=True, download=True)
    testset = DATA_MAP[args.dataset_name](args.data_path, transform=DEF_TFM, train=False, download=True)
    dataset = ConcatDataset([trainset, testset])

    num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    dataloader = DataLoader(dataset, batch_size=args.bs, shuffle=False,
                             num_workers=num_workers, pin_memory=True, persistent_workers=True)

    if model_arch == "siren":
        arch_dir = f"depth{args.hidden_layers}_width{args.hidden_features}_scale{args.first_omega_0}"
    else:
        arch_dir = f"inr_depth{args.hidden_layers}_upscale{args.up_scale}"
        if args.pe_features is not None:
            arch_dir += f"_pe{args.pe_features}"
    siren_save_path = f"{args.siren_path}/{arch_dir}/{args.dataset_name}"
    plot_path = f"plots/{arch_dir}/{args.dataset_name}"
    os.makedirs(plot_path, exist_ok=True)

    # --- Init save directory ---
    init_save_dir = f"{siren_save_path}/inits/{args.siren_prefix}"
    os.makedirs(init_save_dir, exist_ok=True)

    for i in range(10):
        siren_path = f"{siren_save_path}/{args.siren_prefix}_{i}s" 
        os.makedirs(siren_path, exist_ok=True)
    return_path = lambda label, num: f"{siren_save_path}/{args.siren_prefix}_{label}s/net{num}.pth"

    mgrid_len = 28 if args.dataset_name in ["mnist", "fashion"] else 32
    coords_shared = get_mgrid(mgrid_len, 2).to(device)      # (N,2)
    out_features = 3 if args.dataset_name == "cifar" else 1

    # --- Helper: model factory ---
    if model_arch == "inr":
        def make_model():
            return create_fresh_inr_model(
                in_features=2,
                out_features=out_features,
                up_scale=args.up_scale,
                hidden_layers=args.hidden_layers,
                pe_features=args.pe_features,
                fix_pe=args.fix_pe,
                device=device,
            )
    else:
        def make_model():
            return create_fresh_model(
                in_features=2,
                out_features=out_features,
                hidden_features=args.hidden_features,
                hidden_layers=args.hidden_layers,
                first_omega_0=args.first_omega_0,
                hidden_omega_0=args.first_omega_0,
                device=device,
            )

    STEPS, LR = args.total_steps, args.lr

    # =============================================
    # Create model template (used for vmap structure)
    # =============================================
    model_template = make_model()

    # =============================================
    # Prepare initializations based on init_mode
    # =============================================
    if init_mode == "shared_init":
        shared_init_params = get_init_params(model_template)
        init_path = os.path.join(init_save_dir, "shared_init.pth")
        save_init(shared_init_params, init_path)

    elif init_mode == "init_pool":
        init_pool = []
        init_pool.append(get_init_params(model_template))
        save_init(init_pool[0], os.path.join(init_save_dir, "pool_id0.pth"))
        for pool_idx in range(1, args.num_inits):
            fresh = make_model()
            pool_params = get_init_params(fresh)
            init_pool.append(pool_params)
            save_init(pool_params, os.path.join(init_save_dir, f"pool_id{pool_idx}.pth"))
        print(f"[init_pool] created and saved {args.num_inits} initializations")

    elif init_mode == "random_init":
        pass
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    # =============================================
    # Training loop
    # =============================================
    n_train = len(trainset)
    train_inits_collected = []   # used only for init_pool + force_test_from_train

    total_loss = 0
    for b_idx, (targets_b, label) in tqdm(enumerate(dataloader)):
        targets_b = torch.permute(targets_b, (0, 2, 3, 1)).to(device, non_blocking=True)  # (B,H,W,C)
        B = targets_b.shape[0]

        # --- Build batched_params based on init_mode ---
        init_indices = None
        per_sample_inits = None

        if init_mode == "shared_init":
            batched_params = prepare_batched_params_shared(shared_init_params, B)

        elif init_mode == "init_pool":
            if args.force_test_from_train:
                # Training samples draw from pool normally; we collect those inits.
                # Test samples reuse one of the collected training inits (chosen at random).
                per_sample_inits = []
                init_indices = []
                for i in range(B):
                    global_idx = b_idx * args.bs + i
                    if global_idx < n_train:
                        idx = random.randint(0, len(init_pool) - 1)
                        init_indices.append(idx)
                        train_inits_collected.append(init_pool[idx])
                        per_sample_inits.append(init_pool[idx])
                    else:
                        init_p = random.choice(train_inits_collected)
                        init_indices.append(None)
                        per_sample_inits.append(init_p)
                param_dicts = [
                    {k: v.detach().clone().requires_grad_(True) for k, v in p.items()}
                    for p in per_sample_inits
                ]
                batched_params = stack_param_dicts(param_dicts)
            else:
                batched_params, init_indices = prepare_batched_params_pool(init_pool, B)

        elif init_mode == "random_init":
            batched_params, per_sample_inits = prepare_batched_params_random(make_model, B, device)

        # --- Train ---
        final_params_local, buffers_local = train_inr_batched_rank(
            f"{plot_path}/batch{b_idx}",
            model_template,
            coords_batched=coords_shared,
            targets_batched=targets_b,
            batched_params=batched_params,
            steps=STEPS,
            lr=LR,
            amp=True,
            val=True,
            save_plot=b_idx % 100 == 0
        )

        blf, _ = build_batched_loss_and_grad(model_template)
        with torch.no_grad():
            loss_local = blf(model_template, final_params_local, buffers_local, coords_shared, targets_b).mean()
        total_loss += loss_local.item()
        print(f"batch {b_idx+1} mean loss: {loss_local.item():.6f}")

        # --- Save trained params + init together as dict ---
        params = [{k: v[i] for k, v in final_params_local.items()} for i in range(B)]
        for i, param in enumerate(params):
            global_idx = b_idx * args.bs + i
            sample_label = label[i].item()
            save_path = return_path(sample_label, global_idx)

            save_dict = {"params": param}

            if init_mode == "shared_init":
                save_dict["init"] = shared_init_params
            elif init_mode == "init_pool":
                if per_sample_inits is not None:
                    save_dict["init"] = per_sample_inits[i]
                else:
                    save_dict["init"] = init_pool[init_indices[i]]
            elif init_mode == "random_init":
                save_dict["init"] = per_sample_inits[i]

            torch.save(save_dict, save_path)
            print(f"saved {save_path}")

    print(f"total loss: {total_loss/len(dataloader)}")


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default='mnist')
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--total_steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--data_path", type=str, default="/nfs/stak/users/hongsa/INR-Robustness/assets/raw")

    parser.add_argument("--siren_path", type=str, default="/nfs/stak/users/hongsa/INR-Robustness/assets/sirens")
    parser.add_argument("--first_omega_0", type=int, default=30)
    parser.add_argument("--hidden_features", type=int, default=32)
    parser.add_argument("--hidden_layers", type=int, default=1)
    parser.add_argument("--hidden_omega_0", type=float, default=30.0)

    # === Model architecture ===
    parser.add_argument("--model_arch", type=str, default="siren",
                        choices=["siren", "inr"],
                        help="Model architecture: siren = original SIREN, "
                             "inr = DWS INR network")
    # INR-specific options
    parser.add_argument("--up_scale", type=int, default=4,
                        help="INR up_scale factor (hidden_dim = in_dim * up_scale, only for --model_arch inr)")
    parser.add_argument("--pe_features", type=int, default=None,
                        help="Positional encoding features for INR (None = no PE, only for --model_arch inr)")
    parser.add_argument("--fix_pe", type=str2bool, default=True,
                        help="Use fixed positional encoding (only for --model_arch inr with --pe_features)")

    # === Init mode options ===
    parser.add_argument("--init_mode", type=str, default="shared_init",
                        choices=["shared_init", "init_pool", "random_init"],
                        help="Initialization strategy: "
                             "shared_init = single init for all samples, "
                             "init_pool = sample from pool of N inits, "
                             "random_init = independent random init per sample")
    parser.add_argument("--num_inits", type=int, default=10,
                        help="Number of initializations in the pool (only for init_pool mode)")
    parser.add_argument("--force_test_from_train", action="store_true",
                        help="(init_pool only) Test samples reuse one of the pool inits drawn "
                             "during training instead of drawing independently from the pool")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")

    args = parser.parse_args()

    if args.force_test_from_train and args.init_mode != "init_pool":
        parser.error("--force_test_from_train is only meaningful with --init_mode init_pool")

    # Set seeds for reproducibility
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    main(args)