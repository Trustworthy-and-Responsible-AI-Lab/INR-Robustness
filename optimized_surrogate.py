from omegaconf import OmegaConf
import torch.utils
from experiments.data_utils import SirenAndOriginalDataset
from torch.utils.data import DataLoader
import hydra
import torch
from torch import nn
from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures
from experiments.inr2array import AutoEncoder
from torch.utils.data import DataLoader, Dataset
import torch.utils.data
from collections import OrderedDict
import numpy as np
from matplotlib import pyplot as plt
import torch.autograd.forward_ad as fwAD
from tqdm import tqdm

from nfn.common.data import state_dict_to_tensors
from torch import Tensor

# Utility Functions
def get_mgrid(sidelen, dim=2):
    '''Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1.'''
    tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen)])
    mgrid = torch.stack(torch.meshgrid(*tensors), dim=-1)
    return mgrid.reshape(-1, dim)

def get_v(x):
    '''Generates random tensor of x.shape with elements in the range [-1, 1].'''
    return torch.rand(x.shape, device=x.device) * 2 - 1

# SIREN model layers
class SineLayer(nn.Module):
    def __init__(
        self, in_features, out_features, bias=True, is_first=False, omega_0=30
    ):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first

        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)

        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                self.linear.weight.uniform_(
                    -np.sqrt(6 / self.in_features) / self.omega_0,
                    np.sqrt(6 / self.in_features) / self.omega_0,
                )

    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

# INR model
class Siren(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features,
        hidden_layers,
        out_features,
        outermost_linear=False,
        first_omega_0=30.,
        hidden_omega_0=30.,
    ):
        super().__init__()

        self.net = []
        self.net.append(
            SineLayer(
                in_features, hidden_features, is_first=True, omega_0=first_omega_0
            )
        )

        for i in range(hidden_layers):
            self.net.append(
                SineLayer(
                    hidden_features,
                    hidden_features,
                    is_first=False,
                    omega_0=hidden_omega_0,
                )
            )

        if outermost_linear:
            final_linear = nn.Linear(hidden_features, out_features)

            with torch.no_grad():
                final_linear.weight.uniform_(
                    -np.sqrt(6 / hidden_features) / hidden_omega_0,
                    np.sqrt(6 / hidden_features) / hidden_omega_0,
                )

            self.net.append(final_linear)
        else:
            self.net.append(
                SineLayer(
                    hidden_features,
                    out_features,
                    is_first=False,
                    omega_0=hidden_omega_0,
                )
            )

        self.net = nn.Sequential(*self.net)

    def forward(self, coords):
        # coords = coords.clone().detach().requires_grad_(True) # allows to take derivative w.r.t. input
        output = self.net(coords)
        return output, coords

# INR to Embedding Functions
def get_image_inr(img_tensor, total_steps=5000):

    coords, pixels = get_mgrid(28, 2).to("cuda"), img_tensor.view(-1, 1).to("cuda")
    dataset = [(coords, pixels)]

    img_siren = Siren(in_features=2, 
                      out_features=1, 
                      hidden_features=32, 
                      hidden_layers=1, 
                      outermost_linear=True, 
                      first_omega_0=30., 
                      hidden_omega_0=30.).to("cuda")
    
    optim = torch.optim.Adam(img_siren.parameters(), lr=5e-5)

    for step in range(total_steps):
        model_output, _ = img_siren(coords)
        loss = ((model_output - pixels) ** 2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()

    # trained INR model
    return img_siren

# INR to embedding
def get_inr_emb(inr: Siren, nfnet:AutoEncoder):
    wts_and_bs = [state_dict_to_tensors(inr.state_dict())]
    wts_and_bs = torch.utils.data.default_collate(wts_and_bs)
    wsfeat = WeightSpaceFeatures(*wts_and_bs)
    with torch.no_grad():
        emb = nfnet.encode(wsfeat)
    emb = emb.view(1, -1)
    return emb

# img to embedding
def get_img_emb(img:Tensor, nfnet:AutoEncoder, total_steps=5000):
    inr = get_image_inr(img, total_steps)
    emb = get_inr_emb(inr, nfnet)
    return emb
    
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
        with torch.no_grad():
            return self.net(x)

def train_surrogate(trainloader, nfnet, epochs=10, alpha=0.6/7, lr=5e-8):
    surrogate = MLP(in_features=28 * 28, out_features=16 * 256, hidden_features=512, hidden_layers=3).cuda()
    optim = torch.optim.Adam(surrogate.parameters(), lr=lr)

    for epoch in range(epochs):
        epoch_loss = 0
        for inrs, imgs, labels in tqdm(trainloader):
            imgs = imgs.to("cuda")
            batch_loss = 0
            for img in imgs:
                x = img.view(1, -1).to("cuda")
                y = get_img_emb(x, nfnet)
                v = get_v(x)
                x_p = x + alpha * v
                y_p = get_img_emb(x_p, nfnet)

                # Calculate finite difference gradient
                d = (y_p - y) / alpha
                d.requires_grad = True

                # Compute surrogate gradient
                with fwAD.dual_level():
                    dual_input = fwAD.make_dual(x, alpha * v)
                    _, d_hat = fwAD.unpack_dual(surrogate(dual_input))
                    d_hat.requires_grad = True

                # Loss and optimization step
                loss = (d - d_hat).pow(2).mean()
                optim.zero_grad()
                loss.backward()
                optim.step()
                batch_loss += loss.item()

            batch_loss /= len(imgs)
            epoch_loss += batch_loss
            print(f"Batch Loss: {batch_loss:.4f}", flush=True)

        epoch_loss /= len(trainloader)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}", flush=True)
        torch.save(surrogate.state_dict(), f"surrogate-{epoch}.pt")


if __name__ == "__main__":

    # path to inr2array model
    inr2arrayPath = "outputs/2024-01-24/05-34-24/"

    # # path to classifier
    # clfPath = "outputs/2024-02-11/19-06-09/"

    # load the config file
    cfg = OmegaConf.load(inr2arrayPath + ".hydra/config.yaml")

    # load the dataset
    trainset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="train")
    trainloader = DataLoader(trainset, batch_size=4, shuffle=False, num_workers=8, drop_last=False)

    # load inr2array model
    spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(trainloader))[0]).to("cpu"), set_all_dims=True)
    nfnet = hydra.utils.instantiate(cfg.model, spec, dset_data_type=trainset.data_type, compile=False).to("cuda")
    nfnet.load_state_dict(torch.load(inr2arrayPath + "best_nfnet.pt"))
    nfnet.eval()

    # small value for getting finite difference
    # we want eps 0.3 for range [0, 1]
    # so we want eps 0.6 for range [-1, 1]
    # 7 is the number of steps for PGD
    alpha = 0.6 / 7

    train_surrogate(trainloader, nfnet, epochs=10, alpha=alpha)