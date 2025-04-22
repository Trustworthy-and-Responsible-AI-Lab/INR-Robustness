from omegaconf import OmegaConf
from tqdm import tqdm
from experiments.data_utils import SirenAndOriginalDataset
from torch.utils.data import DataLoader
from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures
import hydra
import torch
from torch import nn
from experiments.classify_inr2array import TransformerClassifier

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


# mnist
# inr2arrayPath = "outputs/2024-01-24/05-34-24/"
# clfPath = "outputs/2024-02-11/19-06-09/"

# #fashionmnist
# inr2arrayPath = "outputs/2024-02-11/22-08-04/"
# clfPath = "outputs/2024-02-13/00-09-32/"

# cifar10
inr2arrayPath = "outputs/2024-02-14/16-40-58/"
clfPath = "outputs/2024-03-13/18-49-49/"

# load the config file
cfg = OmegaConf.load(inr2arrayPath + ".hydra/config.yaml")

# load the dataset
trainset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="train")
trainloader = DataLoader(trainset, batch_size=32, shuffle=False, num_workers=8, drop_last=False)

valset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="val")
valloader = DataLoader(valset, batch_size=32, shuffle=False, num_workers=8, drop_last=False)

# load inr2array model
spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(trainloader))[0]).to("cpu"), set_all_dims=True)
nfnet = hydra.utils.instantiate(cfg.model, spec, dset_data_type=trainset.data_type, compile=False).to("cuda")
nfnet.load_state_dict(torch.load(inr2arrayPath + "best_nfnet.pt"))
nfnet.eval()

# load the classifier
clf = TransformerClassifier().cuda()
clf.load_state_dict(torch.load(clfPath + "best.pt"))
clf.eval()

lr = 1e-5
epochs = 10

surrogate = MLP(in_features=32 * 32 * 3, out_features=16 * 256, hidden_features=512, hidden_layers=3).cuda()
optim = torch.optim.Adam(surrogate.parameters(), lr=lr)

for epoch in tqdm(range(epochs)):
    surrogate.train()
    epoch_loss = 0
    for inrs, imgs, labels in tqdm(trainloader):
        imgs = imgs.view(imgs.shape[0], -1).to("cuda")
        params = WeightSpaceFeatures(*inrs).to("cuda")
        with torch.no_grad():
            embs = nfnet.encode(params).view(imgs.shape[0], -1).to("cuda")
        optim.zero_grad()

        embs_pred = surrogate(imgs).to("cuda")
        loss = (embs - embs_pred).pow(2).mean()
        loss.backward()
        optim.step()

        batch_loss = loss.item()
        epoch_loss += batch_loss
    epoch_loss /= len(trainloader)

    # Validation step
    surrogate.eval()
    val_loss = 0
    class_error = 0
    with torch.no_grad():
        for inrs, imgs, labels in valloader:
            imgs = imgs.view(imgs.shape[0], -1).to("cuda")
            labels = labels.to("cuda")
            params = WeightSpaceFeatures(*inrs).to("cuda")
            embs = nfnet.encode(params).view(imgs.shape[0], -1).to("cuda")
            embs_pred = surrogate(imgs).to("cuda")
            loss = (embs - embs_pred).pow(2).mean()

            logits = clf(embs_pred.view(embs.shape[0], 16, 256).to("cuda"))
            class_error += (logits.argmax(dim=1) != labels).sum().item()
            val_loss += loss.item()

    val_loss /= len(valloader)
    class_error /= len(valset)

    print(f"Epoch {epoch + 1}/{epochs}, Validation Loss: {val_loss:.4f}, Classification Error: {class_error:.4f}")

torch.save(surrogate.state_dict(), "cifar10_surrogate.pt")

