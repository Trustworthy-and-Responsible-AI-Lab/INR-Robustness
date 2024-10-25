
from omegaconf import OmegaConf
from experiments.data_utils import SirenAndOriginalDataset
from torch.utils.data import DataLoader
import hydra
import torch
from torch import nn
from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures
from experiments.inr2array import AutoEncoder
from torch.utils.data import DataLoader, Dataset
from collections import OrderedDict
import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm

from nfn.common.data import state_dict_to_tensors
from torch.utils.data import default_collate
import torch.autograd.forward_ad as fwAD
from torch import Tensor

#------------------------------------------------------------

# CLASS DEFINITIONS

# to classify the inr via inr2array model
# class SirenClassifier(nn.Module):

#     def __init__(self, nfnet, clf):
#         super().__init__()
#         self.nfnet = nfnet
#         self.clf = clf
        
#     def forward(self, x: WeightSpaceFeatures):
#         return self.clf(self.nfnet.encode(x))

# to generate inr draining dataset
def get_mgrid(sidelen, dim=2):
    '''Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1.
    sidelen: int
    dim: int'''
    tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen)])
    mgrid = torch.stack(torch.meshgrid(*tensors), dim=-1)
    mgrid = mgrid.reshape(-1, dim)
    return mgrid

# SIREN model layers
class SineLayer(nn.Module):
    # See paper sec. 3.2, final paragraph, and supplement Sec. 1.5 for discussion of omega_0.

    # If is_first=True, omega_0 is a frequency factor which simply multiplies the activations before the
    # nonlinearity. Different signals may require different omega_0 in the first layer - this is a
    # hyperparameter.

    # If is_first=False, then the weights will be divided by omega_0 so as to keep the magnitude of
    # activations constant, but boost gradients to the weight matrix (see supplement Sec. 1.5)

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

    def forward_with_intermediate(self, input):
        # For visualization of activation distributions
        intermediate = self.omega_0 * self.linear(input)
        return torch.sin(intermediate), intermediate

# INR model
class Siren(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features,
        hidden_layers,
        out_features,
        outermost_linear=False,
        first_omega_0=30,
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
        coords = coords.clone().detach().requires_grad_(True) # allows to take derivative w.r.t. input
        output = self.net(coords)
        return output, coords
    
    def forward_with_activations(self, coords, retain_grad=False):
        '''Returns not only model output, but also intermediate activations.
        Only used for visualizing activations later!'''
        activations = OrderedDict()

        activation_count = 0
        x = coords.clone().detach().requires_grad_(True)
        activations['input'] = x
        for i, layer in enumerate(self.net):
            if isinstance(layer, SineLayer):
                x, intermed = layer.forward_with_intermediate(x)
                
                if retain_grad:
                    x.retain_grad()
                    intermed.retain_grad()
                    
                activations['_'.join((str(layer.__class__), "%d" % activation_count))] = intermed
                activation_count += 1
            else: 
                x = layer(x)
                
                if retain_grad:
                    x.retain_grad()
                    
            activations['_'.join((str(layer.__class__), "%d" % activation_count))] = x
            activation_count += 1

        return activations    

# INR to image
def get_image_inr(img_tensor, hidden_features=32, hidden_layers=1, total_steps=5000, omega_0=30.0):

    # Create grid of coordinates and reshape image
    coords = get_mgrid(28, 2).to("cuda")
    pixels = img_tensor.view(-1, 1).to("cuda")

    # Create a dataset and dataloader
    class CustomImageFitting(Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):    
            if idx > 0:
                raise IndexError
            return coords, pixels

    dataset = CustomImageFitting()
    dataloader = DataLoader(dataset, batch_size=1, num_workers=0)

    # Initialize SIREN network
    img_siren = Siren(in_features=2, out_features=1, hidden_features=hidden_features, 
                      hidden_layers=hidden_layers, outermost_linear=True, first_omega_0=omega_0, hidden_omega_0=omega_0)
    img_siren.to("cuda")

    # Set up optimizer
    optim = torch.optim.Adam(lr=5e-5, params=img_siren.parameters())

    model_input, ground_truth = next(iter(dataloader))
    model_input, ground_truth = model_input.to("cuda", non_blocking=True), ground_truth.to("cuda", non_blocking=True)

    # Training loop
    for step in range(total_steps):
        model_output, coords = img_siren(model_input)
        loss = ((model_output - ground_truth)**2).mean()

        optim.zero_grad()
        loss.backward()
        optim.step()

    return img_siren  # Return the trained model (INR)

# INR to embedding
def get_inr_emb(inr: Siren, nfnet:AutoEncoder):
    wts_and_bs = [state_dict_to_tensors(inr.state_dict())]
    wts_and_bs = default_collate(wts_and_bs)
    wsfeat = WeightSpaceFeatures(*wts_and_bs)
    with torch.no_grad():
        emb = nfnet.encode(wsfeat)
    emb = emb.view(1, -1)
    return emb

# img to embedding
def get_img_emb(img:Tensor, nfnet:AutoEncoder):
    inr = get_image_inr(img)
    emb = get_inr_emb(inr, nfnet)
    return emb

# to show the image
def show_img(img_tensor: Tensor):
    img_tensor = img_tensor.view(28, 28).cpu().numpy()
    plt.imshow(img_tensor, cmap='gray')
    plt.show()

# to query image from inr and show it
def show_inr(inr: Siren):
    coords = get_mgrid(28, 2).to("cuda")
    with torch.no_grad():
        img_siren, _ = inr(coords)
    show_img(img_siren)

def get_v(x: Tensor):
    # v is a random tensor of x.shape with every element in the range [-1, 1]
    v = torch.rand(x.shape).to(x.device) * 2 - 1
    return v
    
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
        
#------------------------------------------------------------

# IMPORTING DATA

# path to inr2array model
inr2arrayPath = "outputs/2024-01-24/05-34-24/"

# # path to classifier
# clfPath = "outputs/2024-02-11/19-06-09/"

# load the config file
cfg = OmegaConf.load(inr2arrayPath + ".hydra/config.yaml")

# load the dataset
trainset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="train")
trainloader = DataLoader(trainset, batch_size=4, shuffle=False, num_workers=8, drop_last=False)

# testset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="test")
# testloader = DataLoader(testset, batch_size=4, shuffle=False, num_workers=8, drop_last=False)

# load inr2array model
spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(testloader))[0]).to("cpu"), set_all_dims=True)
nfnet = hydra.utils.instantiate(cfg.model, spec, dset_data_type=testset.data_type, compile=False).to("cuda")
nfnet.load_state_dict(torch.load(inr2arrayPath + "best_nfnet.pt"))
nfnet.eval()

# load the classifier
# clf = TransformerClassifier().cuda()
# clf.load_state_dict(torch.load(clfPath + "best.pt"))
# clf.eval()

# superClf = SirenClassifier(nfnet, clf)
# superClf.eval()

#------------------------------------------------------------

# TRAINING SURROGATE

# small value for getting finite difference
# we want eps 0.3 for range [0, 1]
# so we want eps 0.6 for range [-1, 1]
# 7 is the number of steps for PGD
alpha = 0.6 / 7

# takes in a flattened image and outputs a flattened embedding
surrogate = MLP(in_features=28*28, out_features=16*256, hidden_features=512, hidden_layers=3).cuda()

# set up optimizer for surrogate
optim = torch.optim.Adam(lr=5e-5, params=surrogate.parameters())

for _, imgs, _ in tqdm(trainloader):

    # imgs = [B, 1, 28, 28]
    imgs = imgs.to("cuda")

    # for every image in the batch train the surrogate
    for img in imgs:

        # to flatten the image from [1, 28, 28] to [1, 28*28]
        x = img.view(1, -1)
        y = get_img_emb(x, nfnet)
        # show_img(x)

        # get a random vector v same shape and range as x
        v = get_v(x)
        # p as in perturbed
        x_p = x + alpha * v
        y_p = get_img_emb(x_p, nfnet)
        # show_img(x_p)

        # get the gradient of the black-box model
        d = (y_p - y) / alpha
        d.requires_grad = True

        # get the gradient of the surrogate
        with fwAD.dual_level():
            dual_input = fwAD.make_dual(x, alpha * v)
            dual_output = surrogate(dual_input)
            _, d_hat = fwAD.unpack_dual(dual_output)
            d_hat.requires_grad = True

        # calculate loss for gradients
        loss = (d-d_hat).pow(2).sum()

        # zero the gradients
        optim.zero_grad()

        # backpropagate the loss
        loss.backward()

        # update surrogate
        optim.step()

        print("Loss: ", loss.item())