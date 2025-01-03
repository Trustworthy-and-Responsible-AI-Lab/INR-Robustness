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

# SIREN model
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
    
class BatchSineLayer(nn.Module):
    """
    A batched version of SineLayer that holds B different sets of parameters.
    Each set of parameters corresponds to one "individual MLP" in the batch.
    
    weight: [B, out_features, in_features]
    bias:   [B, out_features]
    """
    def __init__(
        self, 
        B,                  # batch size (# of separate MLPs in parallel)
        in_features, 
        out_features, 
        is_first=False, 
        omega_0=30.0
    ):
        super().__init__()
        self.B = B
        self.in_features = in_features
        self.out_features = out_features

        self.is_first = is_first
        self.omega_0 = omega_0

        # Each network i in [0..B-1] has its own weight/bias
        self.weight = nn.Parameter(
            torch.empty(B, out_features, in_features)
        )
        self.bias = nn.Parameter(
            torch.empty(B, out_features)
        )
        
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                # SIREN "first layer" initialization
                # weight ~ U(-1/in_features, 1/in_features)
                self.weight.uniform_(
                    -1/self.in_features, 
                     1/self.in_features
                )
            else:
                # SIREN hidden layers initialization
                # weight ~ U(-sqrt(6/in_features)/omega_0, sqrt(6/in_features)/omega_0)
                limit = np.sqrt(6 / self.in_features) / self.omega_0
                self.weight.uniform_(-limit, limit)

            # Initialize bias to 0
            self.bias.zero_()

    def forward(self, x):
        """
        x: shape [B, N, in_features]
        
        Returns: 
          out: shape [B, N, out_features]
          out = sin(omega_0 * (x @ W^T + b))
        """
        # We'll do batched matrix multiply:
        # out[i] = x[i] @ weight[i].T + bias[i]
        # for i in [0..B-1].

        # (B, N, out_features) = (B, N, in_features) x (B, in_features, out_features)
        # We'll use torch.baddbmm (batch matrix multiply + broadcast bias).
        
        # Re-arrange for baddbmm:
        # x: [B, N, in_features]
        # weight[i]: [out_features, in_features], but we have [B, out_features, in_features]
        # baddbmm wants: x @ weight.transpose(1,2).
        
        out = torch.baddbmm(
            self.bias.unsqueeze(1),          # shape [B, 1, out_features]
            x,                               # shape [B, N, in_features]
            self.weight.transpose(1, 2)      # shape [B, in_features, out_features]
        )  # => [B, N, out_features]

        # Sine activation
        out = torch.sin(self.omega_0 * out)
        return out

class BatchLinear(nn.Module):
    """
    A batched version of nn.Linear.
    weight: [B, out_features, in_features]
    bias:   [B, out_features]
    """
    def __init__(self, B, in_features, out_features):
        super().__init__()
        self.B = B
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(
            torch.empty(B, out_features, in_features)
        )
        self.bias = nn.Parameter(
            torch.empty(B, out_features)
        )
        self.reset_parameters()
    
    def reset_parameters(self):
        # Initialize like a standard linear
        nn.init.kaiming_uniform_(self.weight.view(self.B*self.out_features, self.in_features), a=np.sqrt(5))
        fan_in = self.in_features
        bound = 1 / np.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        """
        x: [B, N, in_features]
        out: [B, N, out_features]
        """
        out = torch.baddbmm(
            self.bias.unsqueeze(1), 
            x, 
            self.weight.transpose(1,2)
        )
        return out
    
class BatchSiren(nn.Module):
    def __init__(
        self,
        B,                       # number of separate MLPs
        in_features,
        hidden_features,
        hidden_layers,
        out_features,
        outermost_linear=False,
        first_omega_0=30.,
        hidden_omega_0=30.,
    ):
        super().__init__()
        self.B = B

        layers = []

        # 1) First Sine layer
        layers.append(
            BatchSineLayer(
                B=B,
                in_features=in_features,
                out_features=hidden_features,
                is_first=True,
                omega_0=first_omega_0
            )
        )

        # 2) Hidden Sine layers
        for i in range(hidden_layers):
            layers.append(
                BatchSineLayer(
                    B=B,
                    in_features=hidden_features,
                    out_features=hidden_features,
                    is_first=False,
                    omega_0=hidden_omega_0
                )
            )

        # 3) Final layer (either sine or linear)
        if outermost_linear:
            # We'll do a batched linear with SIREN-style init
            final_linear = BatchLinear(B, hidden_features, out_features)
            # SIREN init for final layer
            with torch.no_grad():
                limit = np.sqrt(6 / hidden_features) / hidden_omega_0
                final_linear.weight.uniform_(-limit, limit)
                final_linear.bias.zero_()
            layers.append(final_linear)
        else:
            # final sine layer
            layers.append(
                BatchSineLayer(
                    B=B,
                    in_features=hidden_features,
                    out_features=out_features,
                    is_first=False,
                    omega_0=hidden_omega_0
                )
            )

        self.net = nn.ModuleList(layers)

    def forward(self, coords):
        """
        coords shape: [B, N, in_features]
        Returns: [B, N, out_features]
        """
        x = coords
        for layer in self.net:
            x = layer(x)
        return x

def get_individual_sirens_statedicts(batch_siren):
    """
    Extract state dicts for each individual SIREN inside a BatchSiren.
    
    Args:
        batch_siren (BatchSiren): A trained BatchSiren with B sub-networks
                                  batched along the first dimension of weights/biases.
    Returns:
        List[Dict[str, torch.Tensor]]: A list of length B, where each entry is
                                       a state dict for one individual MLP.
    """
    B = batch_siren.B  # number of MLPs stored in this BatchSiren

    # We'll build one dictionary per sub-network.
    # Each dict key will look like "net.{layer_idx}.weight", "net.{layer_idx}.bias", etc.
    individual_sd_list = [dict() for _ in range(B)]

    # The BatchSiren typically has something like:
    # self.net = nn.ModuleList([...]) 
    # each element is either a BatchSineLayer or a BatchLinear,
    # each containing weight.shape = [B, out_features, in_features] and bias.shape = [B, out_features].
    #
    # We'll iterate over each layer and each named parameter,
    # slicing out param[i] for each i in 0..(B-1).
    for layer_idx, layer in enumerate(batch_siren.net):
        for param_name, param in layer.named_parameters():
            # param is shape [B, ..., ...] depending on weight or bias
            # We want param[i] for each i
            for i in range(B):
                # Construct a key that you can later match with a standard single SIREN’s named parameters.
                key = f"net.{layer_idx}.{param_name}"
                
                # Clone so we get a detached copy
                individual_sd_list[i][key] = param[i].detach().clone()

    return individual_sd_list

def get_image_inr_batched(img_tensor, total_steps=1000):
    batch_size = img_tensor.size(0)
    batch_siren = BatchSiren(
        B=batch_size,
        in_features=2,
        hidden_features=32,
        hidden_layers=1,
        out_features=1,
        outermost_linear=True,
        first_omega_0=30.,
        hidden_omega_0=30.
    ).to("cuda")

    optimizer = torch.optim.Adam(batch_siren.parameters(), lr=5e-4)
    
    # imgs = img_tensor.view(batch_size, -1, 1).to("cuda")
    imgs = img_tensor.unsqueeze(-1).to("cuda")

    coords = get_mgrid(28, 2).to("cuda")
    coords = coords.unsqueeze(0).repeat(batch_size, 1, 1)

    for i in range(total_steps):
        model_output = batch_siren(coords)
        loss = ((model_output - imgs) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    state_dicts = get_individual_sirens_statedicts(batch_siren)
    return state_dicts

def get_inr_emb_batched(state_dicts, nfnet:AutoEncoder):
    batch_size = len(state_dicts)
    wts_and_bs = [state_dict_to_tensors(sd) for sd in state_dicts]
    wts_and_bs = torch.utils.data.default_collate(wts_and_bs)
    wsfeat = WeightSpaceFeatures(*wts_and_bs)
    with torch.no_grad():
        emb = nfnet.encode(wsfeat)
    emb = emb.view(batch_size, -1)
    return emb

def get_img_emb_batched(img_tensor, nfnet:AutoEncoder):
    state_dicts = get_image_inr_batched(img_tensor)
    emb = get_inr_emb_batched(state_dicts, nfnet)
    return emb

# # INR to Embedding Functions
# def get_image_inr(img_tensor, total_steps=5000):

#     coords, pixels = get_mgrid(28, 2).to("cuda"), img_tensor.view(-1, 1).to("cuda")
#     dataset = [(coords, pixels)]

#     img_siren = Siren(in_features=2, 
#                       out_features=1, 
#                       hidden_features=32, 
#                       hidden_layers=1, 
#                       outermost_linear=True, 
#                       first_omega_0=30., 
#                       hidden_omega_0=30.).to("cuda")
    
#     optim = torch.optim.Adam(img_siren.parameters(), lr=5e-5)

#     for step in range(total_steps):
#         model_output, _ = img_siren(coords)
#         loss = ((model_output - pixels) ** 2).mean()
#         optim.zero_grad()
#         loss.backward()
#         optim.step()

#     # trained INR model
#     return img_siren

# # INR to embedding
# def get_inr_emb(inr: Siren, nfnet:AutoEncoder):
#     wts_and_bs = [state_dict_to_tensors(inr.state_dict())]
#     wts_and_bs = torch.utils.data.default_collate(wts_and_bs)
#     wsfeat = WeightSpaceFeatures(*wts_and_bs)
#     with torch.no_grad():
#         emb = nfnet.encode(wsfeat)
#     emb = emb.view(1, -1)
#     return emb

# # img to embedding
# def get_img_emb(img:Tensor, nfnet:AutoEncoder, total_steps=1000):
#     inr = get_image_inr(img, total_steps)
#     emb = get_inr_emb(inr, nfnet)
#     return emb
    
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

def train_surrogate(trainloader, nfnet, epochs=10, alpha=0.6/7, lr=5e-4):
    surrogate = MLP(in_features=28 * 28, out_features=16 * 256, hidden_features=512, hidden_layers=3).cuda()
    optim = torch.optim.Adam(surrogate.parameters(), lr=lr)

    for epoch in range(epochs):
        epoch_loss = 0
        for inrs, imgs, labels in tqdm(trainloader):
            batch_size = imgs.size(0)
            x = imgs.view(batch_size, -1).to("cuda")
            y = get_img_emb_batched(x, nfnet)

            v = get_v(x)
            x_p = x + alpha * v
            y_p = get_img_emb_batched(x_p, nfnet)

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

            epoch_loss += loss.item()
            batch_loss = loss.item()
            print(f"Batch Loss: {batch_loss:.4f}", flush=True)
        
        print(f"Epoch {epoch} Loss: {epoch_loss:.4f}", flush=True)
        torch.save(surrogate.state_dict(), f"./models/surrogate_{epoch}.pt")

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