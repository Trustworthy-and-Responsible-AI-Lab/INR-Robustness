import torch
from torch import nn
from collections import OrderedDict
import modules
from modules import *
from omegaconf import OmegaConf
from experiments.data_utils import SirenAndOriginalDataset
from torch.utils.data import DataLoader
from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures, state_dict_to_tensors
import hydra
from experiments.classify_inr2array import TransformerClassifier
import numpy as np
from torch.utils.data import default_collate
import matplotlib.pyplot as plt
from tqdm import tqdm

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
    
    '''Modules for hypernetwork experiments, Paper Sec. 4.4'''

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

def get_image_inr_batched(img_tensor, total_steps=5000):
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

def load_single_siren_from_batched_dict(
    single_siren: Siren, 
    batched_sd: dict, 
    outermost_linear: bool
):
    """
    Map the keys from a 'batched' state_dict (like "net.0.weight", "net.0.bias")
    to the keys expected by a single Siren instance (like "net.0.linear.weight", etc.)
    then load them into `single_siren`.
    
    Args:
        single_siren: an *uninitialized* Siren() with the same (in_features, hidden_features, hidden_layers, etc.)
        batched_sd: a dictionary with keys like "net.0.weight", "net.0.bias" (from the batch version).
        outermost_linear: True if the single_siren was created with outermost_linear=True.
                         This affects the naming of the final layer.
    
    Returns:
        None. (Modifies single_siren in-place.)
    """

    # We'll build a new dict that has the keys exactly matching single_siren.state_dict().
    remapped_sd = {}
    
    # We'll loop over each layer in single_siren.net and see if it's a SineLayer or a plain Linear:
    for i, layer in enumerate(single_siren.net):
        is_final_layer = (i == len(single_siren.net) - 1)
        
        if isinstance(layer, SineLayer):
            # This layer has parameters named "net.i.linear.weight"/"net.i.linear.bias" in single_siren.
            w_key_single = f"net.{i}.linear.weight" 
            b_key_single = f"net.{i}.linear.bias"
            # In the batched dict, they are "net.{i}.weight", "net.{i}.bias"
            w_key_batched = f"net.{i}.weight"
            b_key_batched = f"net.{i}.bias"

        else:
            # It's a plain nn.Linear (final layer if outermost_linear=True)
            w_key_single = f"net.{i}.weight"
            b_key_single = f"net.{i}.bias"
            # The batched dict also calls them "net.{i}.weight"/"net.{i}.bias"
            w_key_batched = f"net.{i}.weight"
            b_key_batched = f"net.{i}.bias"
        
        # Copy from the batched dict to the single-siren dict
        remapped_sd[w_key_single] = batched_sd[w_key_batched]
        remapped_sd[b_key_single] = batched_sd[b_key_batched]

    # Finally, load into the single_siren
    single_siren.load_state_dict(remapped_sd, strict=True)


# path to img2inr hypernetwork
img2inrPath = "models/mnist_hypernet_24.pt"

# path to inr2array model
inr2arrayPath = "outputs/2024-01-24/05-34-24/"

# path to classifier
clfPath = "outputs/2024-02-11/19-06-09/"

# load the config file
cfg = OmegaConf.load(inr2arrayPath + ".hydra/config.yaml")

testset: SirenAndOriginalDataset = hydra.utils.instantiate(cfg.dset, split="test")
testloader = DataLoader(testset, batch_size=8, shuffle=False, num_workers=8, drop_last=True)

# load the img2inr hypernetwork
# img2inr = ConvolutionalNeuralProcessImplicit2DHypernet(1, 1, image_resolution=28, latent_dim=256).cuda()
# img2inr.load_state_dict(torch.load(img2inrPath))
# img2inr.eval()

# load inr2array model
spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(testloader))[0]).to("cpu"), set_all_dims=True)
nfnet = hydra.utils.instantiate(cfg.model, spec, dset_data_type=testset.data_type, compile=False).to("cuda")
nfnet.load_state_dict(torch.load(inr2arrayPath + "best_nfnet.pt"))
nfnet.eval()

# load the classifier
clf = TransformerClassifier().cuda()
clf.load_state_dict(torch.load(clfPath + "best.pt"))
clf.eval()


correct = 0
for i, (real_inrs, imgs, labels) in enumerate(testloader):

    # if i > 2:
    #     print(i)
    #     break

    imgs = imgs.cuda()
    labels = labels.cuda()

    # get the precomputed inr
    # precomputed_wsfeat = WeightSpaceFeatures(*real_inrs).to("cuda")

    # # get fresh inrs
    # trained_inrs = [get_image_inr(img, total_steps=1000) for img in imgs]
    # trained_state_dicts = [model.state_dict() for model in trained_inrs]
    # wts_and_bs = [state_dict_to_tensors(sd) for sd in trained_state_dicts]
    # wts_and_bs = default_collate(wts_and_bs)
    # trained_wsfeat = WeightSpaceFeatures(*wts_and_bs).to("cuda")

    # get batched inrs
    batched_state_dicts = get_image_inr_batched(imgs, total_steps=200)
    wts_and_bs = [state_dict_to_tensors(sd) for sd in batched_state_dicts]
    wts_and_bs = default_collate(wts_and_bs)
    batched_wsfeat = WeightSpaceFeatures(*wts_and_bs).to("cuda")

    # # get the inr from the img2inr hypernetwork
    # hyper_inrs, _ = img2inr.get_hypo_net_weights({"img_sparse": imgs})
    # hyper_state_dicts = convert_to_state_dicts(hyper_inrs)
    # wts_and_bs = [state_dict_to_tensors(sd) for sd in hyper_state_dicts]
    # wts_and_bs = default_collate(wts_and_bs)
    # hyper_wsfeat = WeightSpaceFeatures(*wts_and_bs).to("cuda")

    # precomputed_embs = nfnet.encode(precomputed_wsfeat)
    # trained_embs = nfnet.encode(trained_wsfeat)
    batched_trained_embs = nfnet.encode(batched_wsfeat)
    # hyper_embs = nfnet.encode(hyper_wsfeat)

    # precomputed_logits = clf(precomputed_embs)
    # trained_logits = clf(trained_embs)
    batched_trained_logits = clf(batched_trained_embs)
    # hyper_logits = clf(hyper_embs)

    # precomputed_pred = torch.argmax(precomputed_logits, dim=1)
    # trained_pred = torch.argmax(trained_logits, dim=1)
    batched_trained_pred = torch.argmax(batched_trained_logits, dim=1)
    # hyper_pred = torch.argmax(hyper_logits, dim=1)

    # print(f'precomputed prediction:',precomputed_pred)
    # print(f'trained prediction:',trained_pred)
    # print(f'batched trained prediction:',batched_trained_pred)
    # print(f'hyper prediction:',hyper_pred)

    # print(f'labels:',labels)

    # precomputed_correct = (precomputed_pred == labels).sum().item()
    # correct += precomputed_correct

    # print(f'Precomputed accuracy:', precomputed_correct/labels.size(0))

    batch_correct = (batched_trained_pred == labels).sum().item()
    correct += batch_correct

    print(f'Batch {i} trained accuracy:', batch_correct/labels.size(0), flush=True)

    # # visualize trained inr and hyper inr using state dicts in two plots one for each
    # trained_inr_models = trained_inrs
    # hyper_inr_model = modules.FCBlock(2, 1, 1, 32, outermost_linear=True, nonlinearity='sine', weight_init=None).cuda()

    # # do subplots for imgs output by trained inr and hyper inr models
    # fig, axs = plt.subplots(2, 4)
    # for i in range(4):
    #     trained_out = trained_inr_models[i](get_mgrid(28).cuda())[0].cpu().detach().numpy().reshape(28, 28)
    #     hyper_inr_model.load_state_dict(hyper_state_dicts[i])
    #     hyper_out = hyper_inr_model(get_mgrid(28).cuda()).cpu().detach().numpy().reshape(28, 28)
    #     axs[0, i].imshow(trained_out, cmap="gray")
    #     axs[1, i].imshow(hyper_out, cmap="gray")
    # plt.show()

    # # visulize batched trained inrs
    # siren_model = Siren(in_features=2, out_features=1, hidden_features=32, hidden_layers=1, outermost_linear=True, first_omega_0=30., hidden_omega_0=30.).cuda()
    # fig, axs = plt.subplots(1, 4)
    # for i in range(4):
    #     load_single_siren_from_batched_dict(siren_model, batched_state_dicts[i], outermost_linear=True)
    #     out = siren_model(get_mgrid(28).cuda())[0].cpu().detach().numpy().reshape(28, 28)
    #     axs[i].imshow(out, cmap="gray")
    # plt.show()
    # plt.close()

print('Accuracy:', correct/10000, flush=True)