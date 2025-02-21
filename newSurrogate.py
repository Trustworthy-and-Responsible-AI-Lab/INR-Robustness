#!/usr/bin/env python
import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.autograd.forward_ad as fwAD
from tqdm import tqdm
import torchvision
import numpy as np
from matplotlib import pyplot as plt

# External dependencies (ensure these are available in your PYTHONPATH)
from omegaconf import OmegaConf
import hydra
from experiments.data_utils import SirenAndOriginalDataset
from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures, params_to_func_params
from experiments.siren_utils import get_batch_siren

# Define a simple MLP as surrogate model
class MLP(nn.Module):
    def __init__(self, in_features, out_features, hidden_features, hidden_layers):
        super(MLP, self).__init__()
        layers = []
        layers.append(nn.Linear(in_features, hidden_features))
        layers.append(nn.ReLU())
        for _ in range(hidden_layers):
            layers.append(nn.Linear(hidden_features, hidden_features))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_features, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)

# A perturbation function that adds uniform noise to a weight tensor.
def perturb_weight(weight, lower, upper):
    noise = (upper - lower) * torch.rand_like(weight) + lower
    return weight + noise

# -------------------------
# Main training and evaluation functions
# -------------------------
def train_one_epoch(trainloader, nfnet, surrogate, optimizer, loss_fn, batch_siren, alpha, lower, upper, device):
    surrogate.train()
    running_loss = 0.0
    for wts_and_bs, _, labels in tqdm(trainloader, desc="Training", leave=False):
        batch_size = labels.shape[0]
        # Create original and perturbed weight features.
        params = WeightSpaceFeatures(*wts_and_bs).to(device)
        # Use a lambda so that we can pass extra parameters.
        perturbed_params = params.map(lambda w: perturb_weight(w, lower, upper))

        # Compute embeddings from the inr2array network.
        embs = nfnet.encode(params).view(batch_size, -1)
        perturbed_embs = nfnet.encode(perturbed_params).view(batch_size, -1)
        delta_embs = perturbed_embs - embs  # difference in embeddings

        # Reconstruct images via the siren.
        imgs = batch_siren(params_to_func_params(params)).clamp(-1, 1).view(batch_size, -1)
        perturbed_imgs = batch_siren(params_to_func_params(perturbed_params)).clamp(-1, 1).view(batch_size, -1)
        delta_imgs = perturbed_imgs - imgs  # difference in images

        # Finite-difference target.
        target = delta_embs / alpha

        # Use forward-mode AD to get the directional derivative of the surrogate.
        with fwAD.dual_level():
            dual_input = fwAD.make_dual(imgs, delta_imgs)
            surrogate_output = surrogate(dual_input)
            # Unpack to get the tangent (derivative) part.
            _, d_hat = fwAD.unpack_dual(surrogate_output)

        loss_val = loss_fn(d_hat, target)
        optimizer.zero_grad()
        loss_val.backward()
        optimizer.step()

        running_loss += loss_val.item()
    avg_loss = running_loss / len(trainloader)
    return avg_loss

def validate_one_epoch(testloader, nfnet, surrogate, loss_fn, batch_siren, alpha, lower, upper, device):
    surrogate.eval()
    running_loss = 0.0
    with torch.no_grad():
        for wts_and_bs, _, labels in tqdm(testloader, desc="Validation", leave=False):
            batch_size = labels.shape[0]
            params = WeightSpaceFeatures(*wts_and_bs).to(device)
            perturbed_params = params.map(lambda w: perturb_weight(w, lower, upper))

            embs = nfnet.encode(params).view(batch_size, -1)
            perturbed_embs = nfnet.encode(perturbed_params).view(batch_size, -1)
            delta_embs = perturbed_embs - embs

            imgs = batch_siren(params_to_func_params(params)).clamp(-1, 1).view(batch_size, -1)
            perturbed_imgs = batch_siren(params_to_func_params(perturbed_params)).clamp(-1, 1).view(batch_size, -1)
            delta_imgs = perturbed_imgs - imgs

            target = delta_embs / alpha

            with fwAD.dual_level():
                dual_input = fwAD.make_dual(imgs, delta_imgs)
                surrogate_output = surrogate(dual_input)
                _, d_hat = fwAD.unpack_dual(surrogate_output)

            loss_val = loss_fn(d_hat, target)
            running_loss += loss_val.item()
    avg_loss = running_loss / len(testloader)
    return avg_loss

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -------------------------
    # Load configurations and datasets
    # -------------------------
    # Paths to pre-trained inr2array model and config
    inr2arrayPath = "outputs/2024-01-24/05-34-24/"

    # Load the Hydra config
    cfg = OmegaConf.load(inr2arrayPath + ".hydra/config.yaml")
    print("Loaded config:\n", cfg)

    # Instantiate datasets.
    testset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="test")
    testloader = DataLoader(testset, batch_size=64, shuffle=False, num_workers=8, drop_last=True)

    trainset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="train")
    trainloader = DataLoader(trainset, batch_size=64, shuffle=True, num_workers=8, drop_last=True)

    # -------------------------
    # Load the pre-trained inr2array model (nfnet)
    # -------------------------
    # We need a single example to create the network specification.
    sample_batch = next(iter(testloader))
    spec = network_spec_from_wsfeat(WeightSpaceFeatures(*sample_batch[0]).to("cpu"), set_all_dims=True)
    nfnet = hydra.utils.instantiate(cfg.model, spec, dset_data_type=testset.data_type, compile=False).to(device)
    nfnet.load_state_dict(torch.load(inr2arrayPath + "best_nfnet.pt"))
    nfnet.eval()  # Freeze inr2array model

    # -------------------------
    # Prepare the surrogate model and optimizer.
    # -------------------------
    # The input is the flattened image (e.g. 28x28 for MNIST) and the output dimension matches
    # the flattened embedding dimension (here assumed 16*256).
    surrogate = MLP(in_features=28 * 28, out_features=16 * 256, hidden_features=512, hidden_layers=3).to(device)
    optimizer = torch.optim.Adam(surrogate.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    # Get the batch siren function (assumes the dataset is 'mnist')
    batch_siren = get_batch_siren('mnist')[0]

    # -------------------------
    # Training Loop
    # -------------------------
    best_val_loss = np.inf
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}:")
        train_loss = train_one_epoch(
            trainloader, nfnet, surrogate, optimizer, loss_fn,
            batch_siren, args.alpha, args.lower, args.upper, device)
        print(f"  Training Loss: {train_loss:.6f}")

        val_loss = validate_one_epoch(
            testloader, nfnet, surrogate, loss_fn,
            batch_siren, args.alpha, args.lower, args.upper, device)
        print(f"  Validation Loss: {val_loss:.6f}")

        # Optionally save the best surrogate model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(surrogate.state_dict(), "./models/best_new_surrogate.pt")
            print("  --> Best surrogate updated and saved.")

        # Optionally save the surrogate model at the end of each epoch
        torch.save(surrogate.state_dict(), f"./models/new_surrogate_epoch_{epoch}.pt")
        print(f"  --> Surrogate model saved at end of epoch {epoch}.")
    print("Training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train surrogate model for INR2Array.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--alpha", type=float, default=0.001, help="Scaling factor for finite differences.")
    parser.add_argument("--lower", type=float, default=-0.001, help="Lower bound for weight perturbation.")
    parser.add_argument("--upper", type=float, default=0.001, help="Upper bound for weight perturbation.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for the surrogate model.")
    args = parser.parse_args()
    main(args)