from omegaconf import OmegaConf
from tqdm import tqdm
from experiments.data_utils import SirenAndOriginalDataset
from torch.utils.data import DataLoader
from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures, state_dict_to_tensors
import hydra
import torch
from torch import nn
from experiments.classify_inr2array import TransformerClassifier
import numpy as np
from torch.utils.data import default_collate
from PGDs import PGD
from matplotlib import pyplot as plt
from experiments.inr2array import AutoEncoder
from nfn.common.data import state_dict_to_tensors

def get_mgrid(sidelen, dim=2):
    '''Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1.'''
    tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen)])
    mgrid = torch.stack(torch.meshgrid(*tensors), dim=-1)
    return mgrid.reshape(-1, dim)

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
        coords = coords.clone().detach().requires_grad_(True) # allows to take derivative w.r.t. input
        output = self.net(coords)
        return output, coords
    
# def get_mgrid(sidelen, dim=2):
#     '''Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1.'''
#     tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen)])
#     mgrid = torch.stack(torch.meshgrid(*tensors), dim=-1)
#     return mgrid.reshape(-1, dim)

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
    
    imgs = img_tensor.view(batch_size, -1, 1).to("cuda")
    # imgs = img_tensor.unsqueeze(-1).to("cuda")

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
    # emb = emb.view(batch_size, -1)
    return emb

def get_img_emb_batched(img_tensor, nfnet:AutoEncoder):
    state_dicts = get_image_inr_batched(img_tensor)
    emb = get_inr_emb_batched(state_dicts, nfnet)
    return emb

class SirenClassifier(nn.Module):

    def __init__(self, nfnet, clf):
        super().__init__()
        self.nfnet = nfnet
        self.clf = clf
        
    def forward(self, x: WeightSpaceFeatures):
        return self.clf(self.nfnet.encode(x))

class SurrogateClassifier(nn.Module):

    def __init__(self, surrogate, clf):
        super().__init__()
        self.surrogate = surrogate
        self.clf = clf

    def forward(self, x):
        return self.clf(self.surrogate(x).view(x.shape[0], 16, 256).to("cuda"))
    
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

class ImageClassifier():

    def __init__(self, sirenClf):
        self.sirenClf = sirenClf

    def forward(self, x):
        models = [get_image_inr(img) for img in x]
        state_dicts= [model.state_dict() for model in models]
        tensors = [state_dict_to_tensors(state_dict) for state_dict in state_dicts]
        collated = default_collate(tensors)
        weights = WeightSpaceFeatures(*collated).to("cuda")
        return self.sirenClf(weights)

# For our surrogate, we will use a simple MLP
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
        return self.net(x)
    
def BatchClassifier(img_tensor, nfnet, clf):
    img_emb = get_img_emb_batched(img_tensor, nfnet)
    pred = clf(img_emb)
    pred = torch.argmax(pred, dim=-1)
    return pred

class BatchClassifierModel():
    def __init__(self, nfnet, clf):
        self.nfnet = nfnet
        self.clf = clf

    def forward(self, x):
        img_emb = get_img_emb_batched(x, self.nfnet)
        pred = self.clf(img_emb)
        return pred
    
# path to inr2array model
inr2arrayPath = "outputs/2024-01-24/05-34-24/"

# path to classifier
clfPath = "outputs/2024-02-11/19-06-09/"

# load the config file
cfg = OmegaConf.load(inr2arrayPath + ".hydra/config.yaml")

# load the dataset
# trainset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="train")
# trainloader = DataLoader(trainset, batch_size=32, shuffle=False, num_workers=8, drop_last=False)

# valset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="val")
# valloader = DataLoader(valset, batch_size=32, shuffle=False, num_workers=8, drop_last=False)

testset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="test")
testloader = DataLoader(testset, batch_size=4, shuffle=False, num_workers=8, drop_last=False)

# load inr2array model
spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(testloader))[0]).to("cpu"), set_all_dims=True)
nfnet = hydra.utils.instantiate(cfg.model, spec, dset_data_type=testset.data_type, compile=False).to("cuda")
nfnet.load_state_dict(torch.load(inr2arrayPath + "best_nfnet.pt"))
nfnet.eval()

# load the classifier
clf = TransformerClassifier().cuda()
clf.load_state_dict(torch.load(clfPath + "best.pt"))
clf.eval()

# load the surrogate
surrogate = MLP(in_features=28 * 28, out_features=16 * 256, hidden_features=512, hidden_layers=3).cuda()
surrogate.load_state_dict(torch.load("./models/new_surrogate_epoch_100.pt"))

sirenClf = SirenClassifier(nfnet, clf)
imgClf = ImageClassifier(sirenClf)
surrogateClf = SurrogateClassifier(surrogate, clf)

correct = 0
total = 0
for inrs, imgs, labels in testloader:
    batch_size = 4
    imgs = imgs.to("cuda").view(-1, 28 * 28)
    labels = labels.to("cuda")
    adv_imgs = PGD(x=imgs,preds=None, y=labels, model=surrogateClf, loss_fn=nn.CrossEntropyLoss(), eps=0.6, gamma=20 * 0.6/20, steps=20, randinit=False, cuda=True).to("cuda")
    
    # check the linf norm of the adversarial perturbation
    print(f'Linf norm of perturbation: {torch.max(torch.abs(adv_imgs - imgs))}')

    adv_imgs = adv_imgs.view(batch_size, 1, 28, 28).detach()

    
    # real_logits = imgClf.forward(imgs.view(4,1,28,28))
    real_logits = BatchClassifier(imgs.view(batch_size, 1, 28, 28), nfnet, clf)

    # surr_logits = surrogateClf(adv_imgs.view(4, 28 * 28))
    real_logits_adv = BatchClassifier(adv_imgs.view(batch_size, 1, 28, 28), nfnet, clf)

    # pred_real = torch.argmax(real_logits, dim=1)
    pred_real = real_logits_adv
    # pred_surr = torch.argmax(surr_logits, dim=1)

    if total % 8 == 0:
        fig, ax = plt.subplots(2, batch_size)
        for i in range(batch_size):
            ax[0][i].imshow(imgs[i].view(28, 28).cpu().detach().numpy(), cmap='gray')
            ax[1][i].imshow(adv_imgs[i].view(28, 28).cpu().detach().numpy(), cmap='gray')
            ax[0][i].title.set_text(f'Label: {labels[i]}')
            ax[1][i].title.set_text(f'Pred: {pred_real[i]}')

        plt.savefig(f'./imgs/adv_{total}.png')
        plt.close()

    correct += torch.sum(pred_real == labels)
    total += len(labels)

    # print(f'Predictions on real pipeline: {pred_real}')
    print(f'Predictions on surr pipeline: {pred_real}')
    print(f'Labels: {labels}')

    if total % 40:
        print(f'Accuracy: {correct / total}')

print(f'Accuracy: {correct / total}')