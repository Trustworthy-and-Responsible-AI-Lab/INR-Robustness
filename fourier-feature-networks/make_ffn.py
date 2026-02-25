import os
import argparse

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.datasets import MNIST, FashionMNIST, CIFAR10
from torchvision import transforms

DATA_MAP = {"mnist": MNIST, "fashion": FashionMNIST, "cifar": CIFAR10}

parser = argparse.ArgumentParser()
parser.add_argument("--data_name", type=str, default="mnist", choices=["mnist", "fashion", "cifar"])
parser.add_argument("--data_path", type=str, default="/mnt/data0/jayoung/INR-Robustness/raw")
parser.add_argument("--ffn_path", type=str, default="/mnt/data0/jayoung/INR-Robustness/raw/ffns")
parser.add_argument("--hidden_layers", type=int, default=4)
parser.add_argument("--hidden_features", type=int, default=256)
parser.add_argument("--embedding_size", type=int, default=256)
parser.add_argument("--scale", type=float, default=10.0)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--training_steps", type=int, default=2000)
parser.add_argument("--bs", type=int, default=64)
parser.add_argument("--ffn_prefix", type=str, default="ffn")
args = parser.parse_args()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(args)


class BatchedFourierFeatureNetwork(nn.Module):
    """
    Batched FFN that trains B networks in parallel using batched matrix operations.

    Instead of vmap, we use shape (B, ...) tensors and bmm for parallel computation.
    """

    def __init__(self, batch_size, in_features, out_features, hidden_layers,
                 hidden_features, embedding_size, scale, device):
        super().__init__()
        self.batch_size = batch_size
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_features = hidden_features
        self.embedding_size = embedding_size
        self.hidden_layers = hidden_layers

        # Fourier encoding B matrix: (B, embedding_size, in_features)
        # Each network gets its own random B matrix
        self.register_buffer('B', torch.randn(batch_size, embedding_size, in_features, device=device) * scale)

        # Build weight tensors for batched computation
        # Input layer: (B, hidden_features, 2*embedding_size)
        input_dim = 2 * embedding_size

        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()

        # Hidden layers
        for i in range(hidden_layers - 1):
            fan_in = input_dim if i == 0 else hidden_features
            fan_out = hidden_features
            # Kaiming initialization
            std = np.sqrt(2.0 / fan_in)
            w = torch.randn(batch_size, fan_out, fan_in, device=device) * std
            b = torch.zeros(batch_size, fan_out, 1, device=device)
            self.weights.append(nn.Parameter(w))
            self.biases.append(nn.Parameter(b))

        # Output layer
        std = np.sqrt(2.0 / hidden_features)
        w = torch.randn(batch_size, out_features, hidden_features, device=device) * std
        b = torch.zeros(batch_size, out_features, 1, device=device)
        self.weights.append(nn.Parameter(w))
        self.biases.append(nn.Parameter(b))

    def forward(self, x):
        """
        Args:
            x: (num_pixels, in_features) - shared coordinates for all networks
        Returns:
            out: (B, num_pixels, out_features)
        """
        # Fourier encoding: x @ B.T for each network
        # x: (N, 2), B: (B, emb, 2) -> x_proj: (B, N, emb)
        x_proj = 2 * np.pi * torch.einsum('ni,bei->bne', x, self.B)
        h = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)  # (B, N, 2*emb)

        # Transpose for bmm: (B, 2*emb, N)
        h = h.transpose(1, 2)

        # Forward through layers
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = torch.bmm(w, h) + b  # (B, hidden, N)
            if i < len(self.weights) - 1:
                h = torch.relu(h)
            else:
                h = torch.sigmoid(h)

        # (B, out_features, N) -> (B, N, out_features)
        return h.transpose(1, 2)

    def get_individual_state_dicts(self):
        """Extract individual state dicts for each network in the batch.

        Format matches SIREN: net.{layer_idx}.linear.weight, net.{layer_idx}.linear.bias
        Plus encoder.B for the Fourier encoding matrix.
        """
        state_dicts = []
        for i in range(self.batch_size):
            state_dict = {
                'encoder.B': self.B[i].cpu(),
            }
            for j, (w, b) in enumerate(zip(self.weights, self.biases)):
                state_dict[f'net.{j}.linear.weight'] = w[i].cpu()
                state_dict[f'net.{j}.linear.bias'] = b[i, :, 0].cpu()
            state_dicts.append(state_dict)
        return state_dicts


def create_coordinate_grid(height, width, device):
    """Create normalized coordinate grid in [0, 1).

    Matches notebook: np.linspace(0, 1, N+1)[:-1]
    """
    y = torch.linspace(0, 1, height + 1, device=device)[:-1]
    x = torch.linspace(0, 1, width + 1, device=device)[:-1]
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
    return coords


def train_batch_parallel(images, args, device, scaler):
    """
    Train multiple FFNs in parallel using batched matrix operations.
    """
    B, C, H, W = images.shape

    # Create coordinate grid (shared across all images)
    coords = create_coordinate_grid(H, W, device)  # (H*W, 2)

    # Target pixel values: (B, H*W, C)
    targets = images.permute(0, 2, 3, 1).reshape(B, -1, C)

    # Create batched model
    model = BatchedFourierFeatureNetwork(
        batch_size=B,
        in_features=2,
        out_features=C,
        hidden_layers=args.hidden_layers,
        hidden_features=args.hidden_features,
        embedding_size=args.embedding_size,
        scale=args.scale,
        device=device
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    compiled_model = torch.compile(model)

    # Training loop with AMP
    compiled_model.train()
    for _ in range(args.training_steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda'):
            pred = compiled_model(coords)  # (B, H*W, C)
            loss = 0.5 * torch.mean((pred - targets) ** 2)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    # Compute final PSNRs
    compiled_model.eval()
    with torch.no_grad():
        pred = compiled_model(coords)  # (B, H*W, C)
        mse = torch.mean((pred - targets) ** 2, dim=(1, 2))  # (B,)
        psnrs = -10 * torch.log10(mse)

    # Extract individual state dicts (from original model, not compiled)
    state_dicts = model.get_individual_state_dicts()

    return state_dicts, psnrs.cpu().tolist(), pred.detach()


def main():
    # Dataset setup
    DEF_TFM = transforms.Compose([
        transforms.ToTensor(),  # Converts to [0, 1]
    ])

    trainset = DATA_MAP[args.data_name](args.data_path, transform=DEF_TFM, train=True, download=True)
    testset = DATA_MAP[args.data_name](args.data_path, transform=DEF_TFM, train=False, download=True)
    dataset = ConcatDataset([trainset, testset])

    dataloader = DataLoader(
        dataset, batch_size=args.bs, shuffle=False,
        num_workers=8, pin_memory=True, persistent_workers=True
    )

    # Setup save paths
    ffn_save_path = f"{args.ffn_path}/depth{args.hidden_layers}_width{args.hidden_features}_emb{args.embedding_size}_scale{args.scale}/{args.data_name}"

    # Create label directories
    for i in range(10):
        label_dir = f"{ffn_save_path}/{args.ffn_prefix}_{i}s"
        os.makedirs(label_dir, exist_ok=True)

    return_path = lambda label, num: f"{ffn_save_path}/{args.ffn_prefix}_{label}s/net{num}.pth"

    all_psnrs = []  # Keep only PSNRs for final stats (small)
    all_labels = []
    scaler = torch.amp.GradScaler('cuda')

    for b_idx, (batch_images, batch_labels) in enumerate(tqdm(dataloader, desc=f"Training {args.data_name}")):
        batch_images = batch_images.to(device)
        B = batch_images.shape[0]

        # Train all FFNs in this batch in parallel
        state_dicts, psnrs, _ = train_batch_parallel(batch_images, args, device, scaler)

        # Save each sample independently
        for i in range(B):
            label = batch_labels[i].item()
            psnr = psnrs[i]
            global_idx = b_idx * args.bs + i

            # Save as {prefix}_{label}s/net{global_idx}.pth
            torch.save(state_dicts[i], return_path(label, global_idx))
            all_psnrs.append(psnr)
            all_labels.append(label)

        del state_dicts

    # Save metadata
    metadata = {
        'total_samples': len(all_psnrs),
        'labels': all_labels,
        'psnrs': all_psnrs,
        'avg_psnr': np.mean(all_psnrs),
        'std_psnr': np.std(all_psnrs),
        'args': vars(args),
    }
    torch.save(metadata, f"{ffn_save_path}/metadata.pt")
    print(f"Training complete. Total images: {len(all_psnrs)}")
    print(f"Average PSNR: {np.mean(all_psnrs):.2f} ± {np.std(all_psnrs):.2f} dB")


if __name__ == "__main__":
    main()
