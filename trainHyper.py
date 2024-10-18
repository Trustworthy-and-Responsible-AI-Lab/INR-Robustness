from torch import nn
from loss_functions import hypo_weight_loss, image_hypernetwork_loss, latent_loss

from experiments.data_utils import SirenAndOriginalDataset
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
import hydra

from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures, NetworkSpec
from nfn.layers import FlattenWeights, UnflattenWeights


from meta_modules import ConvolutionalNeuralProcessImplicit2DHypernet
from loss_functions import image_hypernetwork_loss

# path to inr2array model
inr2arrayPath = "outputs/2024-01-24/05-34-24/"

# path to classifier
clfPath = "outputs/2024-02-11/19-06-09/"

# load the config file
cfg = OmegaConf.load(inr2arrayPath + ".hydra/config.yaml")
# print(cfg)

# load the dataset
testset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="test")
testloader = DataLoader(testset, batch_size=32, shuffle=False, num_workers=8, drop_last=False)

first = next(iter(testloader))

print(testset)

# define loss function
def loss_fn(model_output, gt):
    kl = 0.1
    fw = 100
    img_loss, latent_loss, hypo_weight_loss = image_hypernetwork_loss(None, kl, fw, model_output, gt).values()
    total_loss = img_loss + latent_loss + hypo_weight_loss
    return total_loss

