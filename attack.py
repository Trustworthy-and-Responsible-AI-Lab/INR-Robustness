import torch
from torch import nn
from torchinfo import summary
import numpy as np
from torch.utils import data
from tqdm import tqdm, trange

from torch.autograd import Variable
from torch.utils.data import DataLoader
import torch.nn as nn

from experiments.inr2array import AutoEncoder, PerceiverPooling
from experiments.data_utils import SirenAndOriginalDataset
from nfn.common.data import network_spec_from_wsfeat, state_dict_to_tensors, WeightSpaceFeatures
from experiments.siren_utils import unprocess_img_arr
from PIL import Image

from PGDs import PGD

import hydra
from omegaconf import DictConfig

#model info
class TransformerClassifier(nn.Module):
    def __init__(self, n_classes=10, num_blocks=12):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            512, 4, dim_feedforward=2048, dropout=0.1,
            activation="gelu", layer_norm_eps=1e-05,
            batch_first=True, norm_first=True)
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_blocks)
        self.proj = nn.Linear(256, 512)
        self.pos = nn.Embedding(64, 512)

        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, n_classes)
        )

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        x = self.proj(x)
        x = x + self.pos(torch.arange(0, x.shape[1]).to(x.device))
        x = self.transformer_encoder(x)
        x = x[:, 0, :]
        x = self.classifier(x)
        return x
    
# loading saved embeddings
def load_data(embedding_path):
    emb_data = torch.load(embedding_path)
    embeddings = emb_data["embeddings"]
    labels = emb_data["labels"]
    split_points = emb_data["split_points"]
    return embeddings, labels, split_points

# splitting data into train, val, and test sets
def make_dataset(embeddings, labels, split_points):
    # construct tensordataset from embeddings and labels
    dataset = data.TensorDataset(embeddings, labels)
    # split into train/val/test sets.
    val_point, test_point = split_points
    trainset, valset = data.Subset(dataset, range(val_point)), data.Subset(dataset, range(val_point, test_point))
    testset = data.Subset(dataset, range(test_point, len(dataset)))
    trainloader = data.DataLoader(trainset, batch_size=64, shuffle=True, drop_last=True)
    valloader = data.DataLoader(valset, batch_size=64, shuffle=False, drop_last=True)
    testloader = data.DataLoader(testset, batch_size=64, shuffle=False, drop_last=True)
    return trainloader, valloader, testloader

@torch.no_grad()
def evaluate(loader, model):
    state = model.training
    model.eval()
    acc = 0
    for x, y in tqdm(loader, position=2, leave=False):
        x, y = x.cuda(), y.cuda()
        logits = model(x)
        print(logits.argmax(dim=-1))
        print(y)
        acc += (logits.argmax(dim=-1) == y).float().mean().item()
    model.train(state)
    return acc / len(loader)

# embeddings = input weights for each image [60000, 16, 256]
# labels = ground truth labels for each image [60000]
# split_points = indices for train, val, and test sets [45000, 50000]

embeddings, labels, split_points = load_data("experiments/data/mnist-embeddings.pt")

print(embeddings.shape, labels.shape, split_points)
# print(embeddings[0])
# for vector in embeddings[0]:
#     print(vector)

trainloader_emb, valloader_emb, testloader_emb = make_dataset(embeddings, labels, split_points)

classifier = TransformerClassifier().cuda()
classifier.load_state_dict(torch.load("/nfs/stak/users/gokulea/hpc-share/research/nfn/outputs/2024-02-11/19-06-09/best.pt"))
classifier.eval()
clean_acc = 0
perturbed_acc = 0

# acc = evaluate(testloader_emb, classifier)
# print(acc)

# print(testloader_emb)

for x, y in testloader_emb:
    x, y = x.cuda(), y.cuda()

    x_adv = PGD(x,None,nn.CrossEntropyLoss(), y,classifier, eps=0.3, steps=3, gamma=0.05, norm='linf', randinit=True, cuda=True, cnn=False)
    clean_logits = classifier(x)
    perturbed_logits = classifier(x_adv)
    clean_acc += (clean_logits.argmax(dim=-1) == y).float().mean().item()
    perturbed_acc += (perturbed_logits.argmax(dim=-1) == y).float().mean().item()
    # print(x_adv)
    # print(x)
    # print(y)

print("clean acc: ", clean_acc / len(testloader_emb))
print("perturbed acc: ", perturbed_acc / len(testloader_emb))


# for x in embeddings:
#     sdt = state_dict_to_tensors(x.state_dict())

#     spec = network_spec_from_wsfeat(WeightSpaceFeatures(x,x[0]).to("cpu"), set_all_dims=True)
#     # inp, out = spec.get_io()
#     # print(inp, out)
#     nfnet = AutoEncoder(spec,"mnist").to("cuda")
#     print(nfnet)
#     break

# nfnet.load_state_dict(torch.load("~/hpc-share/research/nfn/outputs/2024-01-24/05-34-24/best_nfnet.pt"))

# print(nfnet)


# unprocess_img_arr takes in a list of embeddings and returns a list of image arrays
# image_arr = unprocess_img_arr(embeddings[:32].cpu().numpy())
# for y in image_arr:
#     img = Image.fromarray(y)
#     # save image
#     img.save('my.png')
#     break

@hydra.main(config_name="main", config_path="./experiments/inr2array_configs", version_base=None)
def load_model(cfg: DictConfig)->None:
    trainset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="train")
    sampler = None
    trainloader = DataLoader(trainset, batch_size=cfg.bs, shuffle=sampler is None, num_workers=8, drop_last=True, sampler=sampler)
    valset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="val")
    spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(trainloader))[0]).to("cpu"), set_all_dims=True)
    nfnet: AutoEncoder = hydra.utils.instantiate(cfg.model, spec, valset.data_type).to("cuda")
    nfnet.load_state_dict(torch.load("outputs/2024-01-24/05-34-24/best_nfnet.pt"))
    nfnet.eval()
    for param in nfnet.parameters():
        param.requires_grad = False
    params = []
    # for x in tqdm(embeddings, position=0, leave=False):
    #     output = nfnet.decoder(x.cuda()).cpu()
    #     params.append(output)

    # for x in embeddings[:32]:
    #     x = x.cuda()
    #     print(x.shape)
    #     params.append(nfnet.decoder(x))

    params = nfnet.decoder(embeddings[0:32].cuda())
    # nspec = network_spec_from_wsfeat(params, set_all_dims=True)
    


    params = params.map(lambda x: x[:32])

    # outs = nfnet(params)
    # img_arr = unprocess_img_arr(outs.cpu().numpy())
    # i = 0
    # for y in img_arr:
    #     img = Image.fromarray(y)
    #     img.save(f'${labels[i]}.png')
    #     i += 1

    # print(outs.shape)

    # params = torch.tensor(params)
    # print(params.shape)
    outs = []
    # for param in params:
        # outs.append(nfnet(param))
    outs.append(nfnet(params))
    outs = torch.cat(outs)
    # print(outs.shape)
    # print(outs)
    img_arr = unprocess_img_arr(outs.cpu().numpy())
    i = 0
    for y in img_arr:
        img = Image.fromarray(y)
        img.save(f'$test{labels[i]}.png')
        i += 1


load_model()