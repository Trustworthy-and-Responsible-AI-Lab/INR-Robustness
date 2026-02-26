import os
import argparse

import torch
from tqdm import tqdm
from torch.utils._pytree import tree_map
from torch.func import functional_call, vmap, grad
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.datasets import MNIST, FashionMNIST, CIFAR10
from torchvision import transforms
from siren_utils import Siren, get_mgrid
from matplotlib import pyplot as plt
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

    
def train_inr_batched_rank(
    plot_name: str,
    aug: int, 
    model_template: torch.nn.Module,
    coords_batched,      # (N,2) 
    targets_batched,     # (B,N,3)
    steps=5000,
    lr=5e-5,
    amp=True,
    val=False,
    save_plot=False
):
    device = targets_batched.device
    model = model_template.to(device) 
    base_params, buffers = extract_params_buffers(model)

    B = targets_batched.shape[0]
    # 샘플별 독립 파라미터 초기화
    param_dicts = []
    for _ in range(B):
        copy_params = {k: v.detach().clone().requires_grad_(True) for k, v in base_params.items()}
        param_dicts.append(copy_params)
    batched_params = stack_param_dicts(param_dicts)  # Dict[str, Tensor[B,...]]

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
                plt.savefig(f"{plot_name}_step{t+1}_aug{aug}.png")
                plt.close()

    return batched_params, buffers


# def collate_targets(batch):
#     # (B,N,3)
#     return torch.stack(batch, dim=0)

# -------------------------
# HYDRA MAIN
# -------------------------
DATA_MAP = {"mnist": MNIST, "fashion": FashionMNIST, "cifar": CIFAR10}
def main(args):
    # rank, world_size, local_rank, device = setup_distributed()
    # is_distributed = world_size > 1
    # is_main = rank == 0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # if is_main:
    print(args)

    DEF_TFM = transforms.Compose([transforms.ToTensor(), transforms.Normalize(torch.Tensor([0.5]), torch.Tensor([0.5]))])
    trainset = DATA_MAP[args.data_name](args.data_path, transform=DEF_TFM, train=True, download=True)
    testset = DATA_MAP[args.data_name](args.data_path, transform=DEF_TFM, train=False, download=True)
    dataset = ConcatDataset([trainset, testset])

    # sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False) if is_distributed else None
    dataloader = DataLoader(dataset, batch_size=args.bs, shuffle=False, # sampler=sampler,
                             num_workers=8, pin_memory=True, persistent_workers=True)

    siren_save_path = f"{args.siren_path}/depth{args.hidden_layers}_width{args.hidden_features}_scale{args.first_omega_0}/{args.data_name}"          
    plot_path = f"plots/{args.hidden_layers}_{args.hidden_features}_{args.first_omega_0}/{args.data_name}"
    os.makedirs(plot_path, exist_ok=True)

    if args.augment:
        end = 20 if args.data_name == "cifar" else 10
        start = 5 if args.data_name == "mnist" else 17

        for i in range(10):
            for a in range(start, end):
                siren_path = f"{siren_save_path}/{args.siren_prefix}_aug{a}_{i}s" 
                os.makedirs(siren_path, exist_ok=True)
        return_path = lambda aug, label, num: f"{siren_save_path}/{args.siren_prefix}_aug{aug}_{label}s/net{num}.pth"
    else: 
        start, end = 0, 1

        for i in range(10):
            siren_path = f"{siren_save_path}/{args.siren_prefix}_{i}s" 
            os.makedirs(siren_path, exist_ok=True)
        return_path = lambda aug, label, num: f"{siren_save_path}/{args.siren_prefix}_{label}s/net{num}.pth"

    mgrid_len = 28 if args.data_name in ["mnist", "fashion"] else 32
    coords_shared = get_mgrid(mgrid_len, 2).to(device)      # (N,2)
    out_features = 3 if args.data_name == "cifar" else 1

    STEPS, LR = args.total_steps, args.lr
    for aug in range(start, end):
        model_template: Siren = Siren(
            in_features=2,
            out_features=out_features,
            hidden_features=args.hidden_features,
            hidden_layers=args.hidden_layers,
            outermost_linear=True,
            first_omega_0=args.first_omega_0,
            hidden_omega_0=args.first_omega_0,
        ).to(device)

        total_loss = 0
        for b_idx, (targets_b, label) in tqdm(enumerate(dataloader)):
            targets_b = torch.permute(targets_b, (0, 2, 3, 1)).to(device, non_blocking=True)  # (B,N,3)

            final_params_local, buffers_local = train_inr_batched_rank(
                f"{plot_path}/batch{b_idx}",
                aug,
                model_template,
                coords_batched=coords_shared,   # (N,2)
                targets_batched=targets_b,      # (B,N,3)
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
            params = [{k: v[i] for k, v in final_params_local.items()}  for i in range(len(targets_b)) ]
            for i, param in enumerate(params):
                torch.save(param, return_path(aug, label[i].item(), b_idx*args.bs+i))
                print(f"saved {return_path(aug, label[i].item(), b_idx*args.bs+i)}")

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
    parser.add_argument("--data_name", type=str, default='mnist')
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--total_steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--data_path", type=str, default="/nfs/stak/users/hongsa/INR-Robustness/raw")
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--augment", type=str2bool, default=False)

    parser.add_argument("--siren_path", type=str, default="/nfs/stak/users/hongsa/INR-Robustness/sirens/ablation_siren")
    parser.add_argument("--siren_prefix", type=str, default="randinit_smaller")
    parser.add_argument("--first_omega_0", type=int, default=30)
    parser.add_argument("--hidden_features", type=int, default=32)
    parser.add_argument("--hidden_layers", type=int, default=1)
    parser.add_argument("--hidden_omega_0", type=float, default=30.0)

    args = parser.parse_args()
    main(args)