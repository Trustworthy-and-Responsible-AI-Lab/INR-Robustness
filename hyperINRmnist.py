from modules import *
from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures, state_dict_to_tensors
from torch.utils.data import default_collate
from omegaconf import OmegaConf
from experiments.data_utils import SirenAndOriginalDataset
import hydra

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

class ConvImgEncoder(nn.Module):
    def __init__(self, channel, image_resolution):
        super().__init__()

        # conv_theta is input convolution
        self.conv_theta = nn.Conv2d(channel, 128, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

        self.cnn = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.ReLU(),
            Conv2dResBlock(256, 256),
            Conv2dResBlock(256, 256),
            Conv2dResBlock(256, 256),
            Conv2dResBlock(256, 256),
            nn.Conv2d(256, 256, 1, 1, 0)
        )

        self.relu_2 = nn.ReLU(inplace=True)
        self.fc = nn.Linear(784, 1)

        self.image_resolution = image_resolution

    def forward(self, I):
        o = self.relu(self.conv_theta(I))
        o = self.cnn(o)

        o = self.fc(self.relu_2(o).view(o.shape[0], 256, -1)).squeeze(-1)
        return o
    
    '''Modules for hypernetwork experiments, Paper Sec. 4.4
'''

import torch
from torch import nn
from collections import OrderedDict
import modules

class HyperNetwork(nn.Module):
    def __init__(self, hyper_in_features, hyper_hidden_layers, hyper_hidden_features, hypo_module):
        '''

        Args:
            hyper_in_features: In features of hypernetwork
            hyper_hidden_layers: Number of hidden layers in hypernetwork
            hyper_hidden_features: Number of hidden units in hypernetwork
            hypo_module: MetaModule. The module whose parameters are predicted.
        '''
        super().__init__()

        hypo_parameters = hypo_module.meta_named_parameters()

        self.names = []
        self.nets = nn.ModuleList()
        self.param_shapes = []
        for name, param in hypo_parameters:
            self.names.append(name)
            self.param_shapes.append(param.size())

            hn = modules.FCBlock(in_features=hyper_in_features, out_features=int(torch.prod(torch.tensor(param.size()))),
                                 num_hidden_layers=hyper_hidden_layers, hidden_features=hyper_hidden_features,
                                 outermost_linear=True, nonlinearity='relu')
            self.nets.append(hn)

            if 'weight' in name:
                self.nets[-1].net[-1].apply(lambda m: hyper_weight_init(m, param.size()[-1]))
            elif 'bias' in name:
                self.nets[-1].net[-1].apply(lambda m: hyper_bias_init(m))

    def forward(self, z):
        '''
        Args:
            z: Embedding. Input to hypernetwork. Could be output of "Autodecoder" (see above)

        Returns:
            params: OrderedDict. Can be directly passed as the "params" parameter of a MetaModule.
        '''
        params = OrderedDict()
        for name, net, param_shape in zip(self.names, self.nets, self.param_shapes):
            batch_param_shape = (-1,) + param_shape
            params[name] = net(z).reshape(batch_param_shape)
        return params


class NeuralProcessImplicit2DHypernet(nn.Module):
    '''A canonical 2D representation hypernetwork mapping 2D coords to out_features.'''
    def __init__(self, in_features, out_features, image_resolution=None, encoder_nl='sine'):
        super().__init__()

        latent_dim = 256
        self.hypo_net = modules.SingleBVPNet(out_features=out_features, type='sine', sidelength=image_resolution,
                                             in_features=2)
        self.hyper_net = HyperNetwork(hyper_in_features=latent_dim, hyper_hidden_layers=3, hyper_hidden_features=256,
                                      hypo_module=self.hypo_net)
        self.set_encoder = modules.SetEncoder(in_features=in_features, out_features=latent_dim, num_hidden_layers=2,
                                              hidden_features=latent_dim, nonlinearity=encoder_nl)
        print(self)

    def freeze_hypernet(self):
        for param in self.hyper_net.parameters():
            param.requires_grad = False

    def get_hypo_net_weights(self, model_input):
        pixels, coords = model_input['img_sub'], model_input['coords_sub']
        ctxt_mask = model_input.get('ctxt_mask', None)
        embedding = self.set_encoder(coords, pixels, ctxt_mask=ctxt_mask)
        hypo_params = self.hyper_net(embedding)
        return hypo_params, embedding

    def forward(self, model_input):
        if model_input.get('embedding', None) is None:
            pixels, coords = model_input['img_sub'], model_input['coords_sub']
            ctxt_mask = model_input.get('ctxt_mask', None)
            embedding = self.set_encoder(coords, pixels, ctxt_mask=ctxt_mask)
        else:
            embedding = model_input['embedding']
        hypo_params = self.hyper_net(embedding)

        model_output = self.hypo_net(model_input, params=hypo_params)
        return {'model_in':model_output['model_in'], 'model_out':model_output['model_out'], 'latent_vec':embedding,
                'hypo_params':hypo_params}


class ConvolutionalNeuralProcessImplicit2DHypernet(nn.Module):
    def __init__(self, in_features, out_features, image_resolution=28, latent_dim=784, partial_conv=False):
        super().__init__()

        if partial_conv:
            self.encoder = modules.PartialConvImgEncoder(channel=in_features, image_resolution=image_resolution)
        else:
            self.encoder = ConvImgEncoder(channel=in_features, image_resolution=image_resolution)
        self.hypo_net = modules.FCBlock(2, 1, 1, 32, outermost_linear=True, nonlinearity='sine', weight_init=None)
        self.hyper_net = HyperNetwork(hyper_in_features=latent_dim, hyper_hidden_layers=1, hyper_hidden_features=256,
                                      hypo_module=self.hypo_net)

    def forward(self, model_input):
        if model_input.get('embedding', None) is None:
            embedding = self.encoder(model_input['img_sparse'])
        else:
            embedding = model_input['embedding']
        
        hypo_params = self.hyper_net(embedding)

        model_output = self.hypo_net(model_input["coords"], params=hypo_params)

        return {'model_out': model_output, 'latent_vec': embedding,
                'hypo_params': hypo_params}

    def get_hypo_net_weights(self, model_input):
        embedding = self.encoder(model_input['img_sparse'])
        hypo_params = self.hyper_net(embedding)
        return hypo_params, embedding

    def freeze_hypernet(self):
        for param in self.hyper_net.parameters():
            param.requires_grad = False
        for param in self.encoder.parameters():
            param.requires_grad = False


############################
# Initialization schemes
def hyper_weight_init(m, in_features_main_net):
    if hasattr(m, 'weight'):
        nn.init.kaiming_normal_(m.weight, a=0.0, nonlinearity='relu', mode='fan_in')
        m.weight.data = m.weight.data / 1.e2

    if hasattr(m, 'bias'):
        with torch.no_grad():
            m.bias.uniform_(-1/in_features_main_net, 1/in_features_main_net)


def hyper_bias_init(m):
    if hasattr(m, 'weight'):
        nn.init.kaiming_normal_(m.weight, a=0.0, nonlinearity='relu', mode='fan_in')
        m.weight.data = m.weight.data / 1.e2

    if hasattr(m, 'bias'):
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
        with torch.no_grad():
            m.bias.uniform_(-1/fan_in, 1/fan_in)

def get_mgrid(sidelen, dim=2):
    '''Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1.
    sidelen: int
    dim: int'''
    tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen)])
    mgrid = torch.stack(torch.meshgrid(*tensors), dim=-1)
    mgrid = mgrid.reshape(-1, dim)
    return mgrid

def convert_to_state_dicts(hypo_params):
    """Convert hypo_params into list of state dicts for individual models"""
    state_dicts = []
    batch_size = next(iter(hypo_params.values())).shape[0]
    
    for i in range(batch_size):
        state_dict = {}
        for key, value in hypo_params.items():
            # Remove batch dimension and convert to regular tensor
            state_dict[key] = value[i].detach().clone()
        state_dicts.append(state_dict)
        
    return state_dicts

import matplotlib.pyplot as plt

class MNISTSirenDataset(torch.utils.data.Dataset):
    def __init__(self, trainMNIST, upsample=1):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.trainMNIST = trainMNIST
        self.upsample = upsample

    def __len__(self):
        return len(self.trainMNIST)

    def __getitem__(self, idx):
        image = torch.Tensor(np.array(self.trainMNIST[idx][0])).reshape((784, 1))

        coord = get_mgrid(28 * self.upsample, 2)
                            
        return image, coord, int(self.trainMNIST[idx][1])

class MNISTClassifierNet(nn.Module):
    def __init__(self, latent_dim=256):
        super(MNISTClassifierNet, self).__init__()
        self.fc1 = nn.Linear(latent_dim, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import torchvision.datasets as datasets

transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Lambda(lambda x: x * 2 - 1)
])

mnist_trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
mnist_testset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

net_3 = ConvolutionalNeuralProcessImplicit2DHypernet(1, 1, image_resolution=28, latent_dim=256).cuda()
loader = DataLoader(MNISTSirenDataset(mnist_trainset), batch_size=32, shuffle=True)


hyper_optim = torch.optim.Adam(lr=5e-5, params=[
                            {'params': net_3.hyper_net.parameters()},
                            {'params': net_3.encoder.parameters()}
                        ])

# path to inr2array model
inr2arrayPath = "outputs/2024-01-24/05-34-24/"

# path to classifier
clfPath = "outputs/2024-02-11/19-06-09/"

# load the config file
cfg = OmegaConf.load(inr2arrayPath + ".hydra/config.yaml")

testset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="test")
testloader = DataLoader(testset, batch_size=8, shuffle=False, num_workers=2, drop_last=True)

# load inr2array model
spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(testloader))[0]).to("cpu"), set_all_dims=True)
nfnet = hydra.utils.instantiate(cfg.model, spec, dset_data_type=testset.data_type, compile=False).to("cuda")
nfnet.load_state_dict(torch.load(inr2arrayPath + "best_nfnet.pt"))
nfnet.eval()

# load the classifier
clf = TransformerClassifier().cuda()
clf.load_state_dict(torch.load(clfPath + "best.pt"))
clf.eval()

# classifier = MNISTClassifierNet().cuda()
# classifier_optimizer = torch.optim.Adam(params=[
#                             {'params': classifier.parameters(), 'lr': 1e-2},
#                             {'params': net_3.encoder.parameters(), 'lr': 5e-5}
#                         ], lr=5e-5)

# net_3.load_state_dict(torch.load("./models/best_mnist_hypernet.pt"))

for e in range(25):
    for i, (img, coords, target) in enumerate(loader):
        
        # model_input, ground_truth = coords# get_mgrid(28, 2), torch.Tensor(np.array(mnist_trainset[step % len(mnist_trainset)][0])).reshape((784, 1))
        # model_input, ground_truth = model_input.cuda(), ground_truth.cuda()
        img, coords = img.cuda(), coords.cuda()
        
        out = net_3({'img_sparse': img.view((32, 1, 28, 28)).cuda(), 'coords': coords.cuda()})

        model_output = out["model_out"]
        embedding = out["latent_vec"]
        hypo_params = out["hypo_params"]

        hypo_params_state_dicts = convert_to_state_dicts(hypo_params)
        wts_and_bs = [state_dict_to_tensors(sd) for sd in hypo_params_state_dicts]
        wts_and_bs = default_collate(wts_and_bs)
        wts_and_bs = WeightSpaceFeatures(*wts_and_bs).to("cuda")

        clf_emb = nfnet.encode(wts_and_bs)

        # classifier
        output = clf(clf_emb)
        loss_classifier = F.nll_loss(output, target.cuda())

        # # classifier
        # output = classifier(embedding)
        # loss_classifier = F.nll_loss(output, target.cuda())

        # # classifier training
        # classifier_optimizer.zero_grad()
        # loss_classifier.backward()
        # classifier_optimizer.step()

        # out = net_3({'img_sparse': img.view((32, 1, 28, 28)).cuda(), 'coords': coords.cuda()})

        # model_output = out["model_out"]
        # embedding = out["latent_vec"]
        # hypo_params = out["hypo_params"]

        all_hypo_params = torch.cat([x.view(-1) for x in list(hypo_params.values())])

        loss = ((model_output.cuda() - (img))**2).mean() + 100 * ((all_hypo_params.cuda())**2).mean() + 0.1 * ((embedding.cuda())**2).mean() + loss_classifier
        
        if not i % 250:
            print("Step %d, Total loss %0.6f, Classifier loss %0.6f" % (i, loss, loss_classifier), flush=True)

            fig, axes = plt.subplots(1,2, figsize=(18,6))
            axes[0].imshow((model_output[0]).cpu().view(28,28).detach().numpy(), cmap="gray")
            axes[1].imshow((img)[0].cpu().view(28,28).detach().numpy(), cmap="gray")
            plt.savefig("./imgs2/" + str(e) + "_" + str(i) + ".png")
            plt.close()
            # plt.show()

        hyper_optim.zero_grad()
        loss.backward()
        hyper_optim.step()
    torch.save(net_3.state_dict(), f"./models/classifier_mnist_hypernet_{e}.pt")