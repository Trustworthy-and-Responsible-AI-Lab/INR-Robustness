from tqdm import tqdm
from omegaconf import OmegaConf 
import hydra
from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures
from torch.utils.data import DataLoader
import torch
from torch import nn
from experiments.classify_inr2array import TransformerClassifier
from nfn.layers import FlattenWeights, UnflattenWeights
from PGDs import PGD_wsfeat
from experiments.data_utils import SirenAndOriginalDataset
from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures
from torch.utils.data import DataLoader
import torch
from torch import nn
import json

class SirenClassifier(nn.Module):

    def __init__(self, nfnet, clf):
        super().__init__()
        self.nfnet = nfnet
        self.clf = clf
        
    def forward(self, x: WeightSpaceFeatures):
        return self.clf(self.nfnet.encode(x))


# path to inr2array model
inr2arrayPath = "outputs/2024-02-11/22-08-04/"


# path to classifier
clfPath = "outputs/2024-02-13/00-09-32/"


# load the config file
cfg = OmegaConf.load(inr2arrayPath + ".hydra/config.yaml")
print(cfg)


# load the dataset
testset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="test")
testloader = DataLoader(testset, batch_size=200, shuffle=False, num_workers=8, drop_last=False)


# load inr2array model
spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(testloader))[0]).to("cpu"), set_all_dims=True)
nfnet = hydra.utils.instantiate(cfg.model, spec, dset_data_type=testset.data_type, compile=False).to("cuda")
nfnet.load_state_dict(torch.load(inr2arrayPath + "best_nfnet.pt"))
nfnet.eval()


# load the classifier
clf = TransformerClassifier().cuda()
clf.load_state_dict(torch.load(clfPath + "best.pt"))
clf.eval()


# calculate the min, max, mean, and std of the weights and biases
weight_list = []

net_spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(testloader))[0]).to("cpu"), set_all_dims=True)
flattener = FlattenWeights(net_spec)

for wts_and_bs, _, label in tqdm(testloader):
    params = WeightSpaceFeatures(*wts_and_bs)
    weight_list.append(flattener(params))

weight_list = torch.cat(weight_list, dim=0)
# print(weight_list.shape)

std, mean = torch.std_mean(weight_list)
maximum = torch.max(weight_list)
minimum = torch.min(weight_list)
stats = {"mean": mean.item(), "std": std.item(), "max": maximum.item(), "min": minimum.item()}
print(stats)


# create the super classifier
superClf = SirenClassifier(nfnet, clf)
superClf.eval()

# initilize epsilons, steps, and gammas
epsList = [0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]
stepsList = [10, 20, 100]
gammaList = [0.0001]

perturbedOccurences = 0
perturbedAccuracies = []

# loop through the epsilons, steps, and gammas using tqdm
for eps in tqdm(epsList, position=0):
    for steps in tqdm(stepsList, leave=False):
        for gamma in gammaList:
            perturbedOccurences = 0
            for wts_and_bs, _, label in tqdm(testloader, leave=False):
                params = WeightSpaceFeatures(*wts_and_bs)
                label = label.to("cuda")
                adv_params = PGD_wsfeat(
                                        params, 
                                        None, 
                                        nn.CrossEntropyLoss(), 
                                        label, 
                                        superClf, 
                                        eps = eps, 
                                        steps=steps, 
                                        gamma = gamma, 
                                        randinit = True, 
                                        cuda = True, 
                                        cnn = False, 
                                        minimum = stats['min'], 
                                        maximum = stats['max'], 
                                        mean = stats['mean'],
                                        std = stats['std']
                                        )
                adv_params = adv_params.to("cuda")
                params = params.to("cuda")

                with torch.no_grad():
                    pred_perturbed = superClf(adv_params)

                logit_perturbed = torch.argmax(pred_perturbed, dim=1)
                perturbedOccurences += torch.sum(logit_perturbed == label).item()
            
            dataPoint = {
                "eps": eps,
                "steps": steps,
                "gamma": gamma,
                "accuracy": perturbedOccurences / len(testset)
            }
            # print(dataPoint)

            perturbedAccuracies.append(dataPoint)
            # append the json file with the dataPoint
            with open("preEmbeddingAttackFashion.json", "w") as f:
                json.dump(perturbedAccuracies, f)

# save the perturbed accuracies into a json file
with open("preEmbeddingAttackFashion.json", "w") as f:
    json.dump(perturbedAccuracies, f)