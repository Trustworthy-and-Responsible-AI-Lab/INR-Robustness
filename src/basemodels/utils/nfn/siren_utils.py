import math
import numpy as np
import torch
from torch import nn
# from functorch import functional_call, functional_call, functional_call_with_buffers, vmap
from torch.func import vmap, functional_call
from .nfn.common import NetworkSpec


def get_mgrid(sidelen, dim=2):
    """Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1.
    sidelen: int
    dim: int"""
    tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen)])
    mgrid = torch.stack(torch.meshgrid(*tensors, indexing='ij'), dim=-1)
    mgrid = mgrid.reshape(-1, dim)
    return mgrid


def get_mgrid_ffn(height, width):
    """Generates a flattened grid of (x,y) coordinates in [0, 1) range.

    Matches make_ffn.py: np.linspace(0, 1, N+1)[:-1]
    Returns coords in (x, y) order matching make_ffn.py convention.
    """
    y = torch.linspace(0, 1, height + 1)[:-1]
    x = torch.linspace(0, 1, width + 1)[:-1]
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
    return coords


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
            else: # xavier uniform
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
        **args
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
        output = self.net(coords)
        return output, coords


IMG_shapes = {"mnist": (28, 28, 1), "cifar": (32, 32, 3), "fashion": (28, 28, 1)}


class FourierEncoder(nn.Module):
    """Fourier feature encoding for FFN.

    Transforms input coordinates using: γ(x) = [sin(2πBx), cos(2πBx)]
    where B is a random matrix (encoder.B in the state dict).

    Matches make_ffn.py: sin first, then cos.

    Note: B is stored as a non-trainable parameter (not buffer) so that it's
    included in functional_call() params. This allows uniform handling with SIREN
    in the inr2array pipeline. The requires_grad=False ensures it's not trained.
    """
    def __init__(self, in_features, embedding_size, scale=10.0):
        super().__init__()
        # B matrix for Fourier features - shape (embedding_size, in_features)
        # Use Parameter with requires_grad=False so it's in params but not trained
        self.B = nn.Parameter(torch.randn(embedding_size, in_features) * scale, requires_grad=False)

    def forward(self, coords):
        # coords: (N, in_features)
        # B: (embedding_size, in_features)
        # Project: coords @ B.T -> (N, embedding_size)
        proj = 2 * np.pi * (coords @ self.B.T)
        # sin first, then cos (matches make_ffn.py)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class FFNLayer(nn.Module):
    """Single FFN layer with a linear transform.

    Wraps nn.Linear to produce state_dict keys like 'net.{i}.linear.weight/bias'
    to match make_ffn.py serialization format.
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)


class FFN(nn.Module):
    """Fourier Feature Network - matches make_ffn.py architecture.

    Architecture: coords -> FourierEncoding(B) -> MLP with ReLU -> sigmoid output

    State dict keys: encoder.B, net.{i}.linear.weight, net.{i}.linear.bias
    """
    def __init__(
        self,
        in_features,
        hidden_features,
        hidden_layers,
        out_features,
        embedding_size=256,
        scale=10.0,
        # Legacy aliases for backwards compatibility
        num_fourier_features=None,
        fourier_scale=None,
        **args
    ):
        super().__init__()

        # Handle legacy parameter names
        if num_fourier_features is not None:
            embedding_size = num_fourier_features
        if fourier_scale is not None:
            scale = fourier_scale

        self.hidden_layers = hidden_layers

        # Fourier feature encoding
        self.encoder = FourierEncoder(in_features, embedding_size, scale)
        fourier_out_dim = embedding_size * 2  # sin and cos

        # MLP layers using FFNLayer for proper serialization
        # Architecture from make_ffn.py: hidden_layers-1 hidden layers + 1 output layer
        self.net = nn.ModuleList()

        # First hidden layer (from Fourier features)
        in_dim = fourier_out_dim
        for i in range(hidden_layers - 1):
            fan_in = in_dim if i == 0 else hidden_features
            self.net.append(FFNLayer(fan_in, hidden_features))

        # Output layer
        fan_in = fourier_out_dim if hidden_layers == 1 else hidden_features
        self.net.append(FFNLayer(fan_in, out_features))

    def forward(self, coords):
        # Apply Fourier encoding
        x = self.encoder(coords)

        # MLP with ReLU for hidden layers, sigmoid for output (matches make_ffn.py)
        for i, layer in enumerate(self.net[:-1]):
            x = torch.relu(layer(x))

        # Final layer with sigmoid activation (matches make_ffn.py)
        output = torch.sigmoid(self.net[-1](x))
        return output, coords

    def forward_no_sigmoid(self, coords):
        """Forward without sigmoid - useful for some applications."""
        x = self.encoder(coords)
        for i, layer in enumerate(self.net[:-1]):
            x = torch.relu(layer(x))
        output = self.net[-1](x)
        return output, coords


# Default FFN kwargs (matches make_ffn.py defaults)
FFN_kwargs = {
    "mnist": {
        "in_features": 2,
        "hidden_features": 256,
        "hidden_layers": 4,
        "out_features": 1,
        "embedding_size": 256,
        "scale": 10.0,
    },
    "fashion": {
        "in_features": 2,
        "hidden_features": 256,
        "hidden_layers": 4,
        "out_features": 1,
        "embedding_size": 256,
        "scale": 10.0,
    },
    "cifar": {
        "in_features": 2,
        "hidden_features": 256,
        "hidden_layers": 4,
        "out_features": 3,
        "embedding_size": 256,
        "scale": 10.0,
    },
}
SIREN_kwargs = {
    "mnist": {
        "first_omega_0": 30,
        "hidden_features": 32,
        "hidden_layers": 1,
        "hidden_omega_0": 30.0,
        "in_features": 2,
        "out_features": 1,
        "outermost_linear": True,
    },
    "fashion": {
        "first_omega_0": 30,
        "hidden_features": 32,
        "hidden_layers": 1,
        "hidden_omega_0": 30.0,
        "in_features": 2,
        "out_features": 1,
        "outermost_linear": True,
    },
    "cifar": {
        "first_omega_0": 30,
        "hidden_features": 32,
        "hidden_layers": 1,
        "hidden_omega_0": 30.0,
        "in_features": 2,
        "out_features": 3,
        "outermost_linear": True,
    },
}
def get_batch_inr(dset_type, inr_type="siren", inr_config=None, device="cuda"):
    """Unified function to get batch INR renderer for either SIREN or FFN.

    Args:
        dset_type: 'mnist', 'fashion', or 'cifar'
        inr_type: 'siren' or 'ffn'
        inr_config: Optional config dict for INR architecture
        device: Device to place the model on

    Returns:
        (batch_render_fn, initial_params) tuple
        - batch_render_fn takes (params,) and returns images
    """
    if inr_type == "ffn":
        return get_batch_ffn(dset_type, ffn_config=inr_config, device=device)
    else:
        return get_batch_siren(dset_type, siren_config=inr_config, device=device)

def get_batch_siren(dset_type, siren_config=None, device="cuda"):
    if siren_config:
        siren_kwargs = {
            "first_omega_0": siren_config['first_omega_0'],
            "hidden_features": siren_config['hidden_features'],
            "hidden_layers": siren_config['hidden_layers'],
            "hidden_omega_0": siren_config['hidden_omega_0'],
            "in_features": SIREN_kwargs[dset_type]['in_features'],
            "out_features": SIREN_kwargs[dset_type]['out_features'],
            "outermost_linear": SIREN_kwargs[dset_type]['outermost_linear'],
        }
        siren = Siren(**siren_kwargs).to(device)
    else:
        siren = Siren(**SIREN_kwargs[dset_type]).to(device)
    
    # 파라미터 이름과 초기값
    param_names = list(dict(siren.named_parameters()).keys())
    initial_params = tuple(p.clone() for p in siren.parameters())
    
    mgrid_len = 28 if dset_type in ["mnist", "fashion"] else 32
    coords = get_mgrid(mgrid_len, 2).to(device)
    img_shape = IMG_shapes[dset_type]
    
    def func_inp(params_tuple):
        params_dict = dict(zip(param_names, params_tuple))
        values = functional_call(siren, params_dict, (coords,))[0]
        return torch.permute(values.reshape(*img_shape), (2, 0, 1))
    
    return vmap(func_inp, in_dims=(0,)), initial_params

# def get_batch_siren(dset_type, siren_config=None, device="cuda"):
#     if siren_config:
#         siren_kwargs = {
#             "first_omega_0": siren_config['first_omega_0'],
#             "hidden_features": siren_config['hidden_features'],
#             "hidden_layers": siren_config['hidden_layers'],
#             "hidden_omega_0": siren_config['hidden_omega_0'],
#             "in_features": SIREN_kwargs[dset_type]['in_features'],
#             "out_features": SIREN_kwargs[dset_type]['out_features'],
#             "outermost_linear": SIREN_kwargs[dset_type]['outermost_linear'],
#             }
#         siren = Siren(**siren_kwargs)
#     else:
#         siren = Siren(**SIREN_kwargs[dset_type])
#     print(siren)
#     func_model, initial_params = functional_call(siren)
#     mgrid_len = 28 if dset_type in ["mnist", "fashion"] else 32
#     coords = get_mgrid(mgrid_len, 2).to(device)
#     img_shape = IMG_shapes[dset_type]
#     def func_inp(p):
#         values = func_model(p, coords)[0]
#         return torch.permute(values.reshape(*img_shape), (2, 0, 1))
#     return torch.vmap(func_inp, (0,)), initial_params


def get_batch_ffn(dset_type, ffn_config=None, device="cuda"):
    """Create a batch FFN rendering function.

    Similar to get_batch_siren but for Fourier Feature Networks.
    encoder.B is a non-trainable parameter (not buffer) so functional_call works.

    Uses [0, 1) coordinate range to match make_ffn.py.

    Args:
        dset_type: Dataset type ('mnist', 'fashion', 'cifar')
        ffn_config: Config dict or INRConfig object. Accepts either:
            - hidden_features/hidden_layers (direct FFN params)
            - width/depth (INRConfig style, will be mapped)
        device: Device to place the model on
    """
    ffn = FFN(**FFN_kwargs[dset_type])
    print(ffn)
    func_model, initial_params = functional_call(ffn)

    # Use [0, 1) coordinate grid to match make_ffn.py
    img_shape = IMG_shapes[dset_type]
    height, width = img_shape[0], img_shape[1]
    coords = get_mgrid_ffn(height, width).to(device)

    def func_inp(p):
        values = func_model(p, coords)[0]
        return torch.permute(values.reshape(*img_shape), (2, 0, 1))

    return torch.vmap(func_inp, (0,)), initial_params



def get_spatial_batch_inr(dset_type, inr_type="siren", inr_config=None, device="cuda"):
    if inr_type == "ffn":
        return get_spatial_batch_ffn(dset_type, ffn_config=inr_config, device=device)
    else:
        return get_spatial_batch_siren(dset_type, siren_config=inr_config, device=device)
def get_spatial_batch_siren(dset_type, siren_config=None, device="cuda"):
    if siren_config:
        siren_kwargs = {
            "first_omega_0": siren_config['first_omega_0'],
            "hidden_features": siren_config['hidden_features'],
            "hidden_layers": siren_config['hidden_layers'],
            "hidden_omega_0": siren_config['hidden_omega_0'],
            "in_features": SIREN_kwargs[dset_type]['in_features'],
            "out_features": SIREN_kwargs[dset_type]['out_features'],
            "outermost_linear": SIREN_kwargs[dset_type]['outermost_linear'],
        }
        siren = Siren(**siren_kwargs).to(device)
    else:
        siren = Siren(**SIREN_kwargs[dset_type]).to(device)
    
    param_names = list(dict(siren.named_parameters()).keys())
    initial_params = tuple(p.clone() for p in siren.parameters())
    
    mgrid_len = 28 if dset_type in ["mnist", "fashion"] else 32
    coords = get_mgrid(mgrid_len, 2).to(device)
    img_shape = IMG_shapes[dset_type]
    
    def siren_at_coord(params_tuple, coord):
        params_dict = dict(zip(param_names, params_tuple))
        return functional_call(siren, params_dict, (coord[None],))[0].squeeze(0)
    
    batch_siren_at_coord = vmap(siren_at_coord, (0, 0))
    
    def spatial_siren(params):
        width = int(math.sqrt(params[0].shape[0]))
        def reshape(arr):
            return arr.reshape(width, width, *arr.shape[1:])
        params = tuple(reshape(p) for p in params)
        param_idcs = torch.round((params[0].shape[0] - 1) * (coords + 1) / 2).long()
        idxd_params = tuple(p[param_idcs[:, 0], param_idcs[:, 1]] for p in params)
        values = batch_siren_at_coord(idxd_params, coords)
        return torch.permute(values.reshape(*img_shape), (2, 0, 1))
    
    return vmap(spatial_siren, in_dims=(0,)), initial_params

def get_spatial_batch_ffn(dset_type, ffn_config=None, device="cuda"):
    """Create a spatial batch FFN rendering function.

    Similar to get_spatial_batch_siren but for Fourier Feature Networks.
    Uses [0, 1) coordinate range to match make_ffn.py.
    """
    # if ffn_config:
    #     if hasattr(ffn_config, 'width'):
    #         hidden_features = ffn_config.width
    #         hidden_layers = ffn_config.depth
    #     elif isinstance(ffn_config, dict):
    #         hidden_features = ffn_config.get('hidden_features', ffn_config.get('width', 256))
    #         hidden_layers = ffn_config.get('hidden_layers', ffn_config.get('depth', 4))
    #     else:
    #         hidden_features = 256
    #         hidden_layers = 4

    #     ffn_kwargs = {
    #         "hidden_features": hidden_features,
    #         "hidden_layers": hidden_layers,
    #         "in_features": FFN_kwargs[dset_type]['in_features'],
    #         "out_features": FFN_kwargs[dset_type]['out_features'],
    #         "embedding_size": ffn_config.get('embedding_size', 256) if isinstance(ffn_config, dict) else getattr(ffn_config, 'embedding_size', 256),
    #         "scale": ffn_config.get('scale', 10.0) if isinstance(ffn_config, dict) else getattr(ffn_config, 'scale', 10.0),
    #     }
    #     ffn = FFN(**ffn_kwargs)
    # else:
    ffn = FFN(**FFN_kwargs[dset_type])

    func_model, initial_params = functional_call(ffn)
    img_shape = IMG_shapes[dset_type]
    height, width = img_shape[0], img_shape[1]
    coords = get_mgrid_ffn(height, width).to(device)

    def ffn_at_coord(params, coord):
        # Evaluate FFN at a single coordinate
        return func_model(params, coord[None])[0].squeeze(0)

    batch_ffn_at_coord = vmap(ffn_at_coord, (0, 0))

    def spatial_ffn(params):
        # params is a list of tensors, each of shape (width^2, ...).
        param_width = int(math.sqrt(params[0].shape[0]))
        def reshape(arr):
            return arr.reshape(param_width, param_width, *arr.shape[1:])
        # each param now has shape (param_width, param_width, ...)
        params = [reshape(p) for p in params]
        # Map [0, 1) coords to param indices
        param_idcs = torch.round((params[0].shape[0] - 1) * coords).long().cpu()
        idxd_params = [p[param_idcs[:, 1], param_idcs[:, 0]] for p in params]  # Note: y,x order for indexing
        values = batch_ffn_at_coord(idxd_params, coords)
        return torch.permute(values.reshape(*img_shape), (2, 0, 1))

    return vmap(spatial_ffn, (0,)), initial_params


def get_spatial_batch_inr(dset_type, inr_type="siren", inr_config=None, device="cuda"):
    """Unified function to get spatial batch INR renderer for either SIREN or FFN.

    Args:
        dset_type: 'mnist', 'fashion', or 'cifar'
        inr_type: 'siren' or 'ffn'
        inr_config: Optional config dict for INR architecture
        device: Device to place the model on

    Returns:
        (batch_render_fn, initial_params) tuple
    """
    if inr_type == "ffn":
        return get_spatial_batch_ffn(dset_type, ffn_config=inr_config, device=device)
    else:
        return get_spatial_batch_siren(dset_type, siren_config=inr_config, device=device)


def unprocess_img_arr(arr):
    arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.shape[-1] == 1:
        arr = arr.squeeze(-1)
    arr = np.clip(arr, -1, 1)
    return (255 * (arr + 1) / 2).astype(np.uint8)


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


class SimpleHyperNetwork(nn.Module):
    def __init__(self, network_spec: NetworkSpec, in_size, hidden_size=256, hidden_layers=1):
        super().__init__()
        self.network_spec = network_spec
        layers = [nn.Linear(in_size, hidden_size), nn.ReLU()]
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())
        num_params = network_spec.get_num_params()
        layers.append(nn.Linear(hidden_size, num_params))
        self.hnet = nn.Sequential(*layers)

    def forward(self, x):
        return self.hnet(x)


class HyperNetwork(nn.Module):
    def __init__(self, network_spec: NetworkSpec, in_size, hidden_size=256, hidden_layers=1):
        super().__init__()
        self.network_spec = network_spec
        self.hnets = nn.ModuleList([])
        # construct a hypernetwork for each weight and bias in each layer
        for i in range(len(network_spec)):
            self.hnets.append(self._get_hnet(in_size, network_spec.weight_spec[i].shape, hidden_size, hidden_layers))
            self.hnets.append(self._get_hnet(in_size, network_spec.bias_spec[i].shape, hidden_size, hidden_layers))

    def _get_hnet(self, in_size, out_shape, hidden_size, hidden_layers=1):
        out_size = np.prod(out_shape)
        hnet = [nn.Linear(in_size, hidden_size), nn.ReLU()]
        for _ in range(hidden_layers):
            hnet.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
        hnet.append(nn.Linear(hidden_size, out_size))
        hnet = nn.Sequential(*hnet)
        # Following: https://github.com/vsitzmann/siren/blob/master/meta_modules.py#L135
        if len(out_shape) == 1:  # outputting bias
            hnet[-1].apply(hyper_bias_init)
        else:  # outputting weight
            hnet[-1].apply(lambda m: hyper_weight_init(m, out_shape[-1]))
        return hnet

    def forward(self, x):
        outs = []
        for hnet in self.hnets:
            outs.append(hnet(x))
        return torch.cat(outs, dim=1)