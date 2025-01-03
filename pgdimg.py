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
surrogate.load_state_dict(torch.load("./models/surrogate_0.pt"))

sirenClf = SirenClassifier(nfnet, clf)
imgClf = ImageClassifier(sirenClf)
surrogateClf = SurrogateClassifier(surrogate, clf)

correct = 0
total = 0
for inrs, imgs, labels in testloader:
    imgs = imgs.to("cuda").view(-1, 28 * 28)
    labels = labels.to("cuda")
    adv_imgs = PGD(x=imgs,preds=None, y=labels, model=surrogateClf, loss_fn=nn.CrossEntropyLoss(), eps=0.3, gamma= 10 * 0.3/7, steps=7, randinit=False, cuda=True).to("cuda")
    adv_imgs = adv_imgs.view(4, 1, 28, 28).detach()


    
    real_logits = imgClf.forward(adv_imgs)
    # surr_logits = surrogateClf(adv_imgs.view(4, 28 * 28))

    pred_real = torch.argmax(real_logits, dim=1)
    # pred_surr = torch.argmax(surr_logits, dim=1)

    if total % 8 == 0:
        fig, ax = plt.subplots(2, 4)
        for i in range(4):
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

    if total == 40:
        break

print(f'Accuracy: {correct / total}')