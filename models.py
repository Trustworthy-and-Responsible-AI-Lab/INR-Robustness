import torch
from torch import nn
import numpy as np
from advertorch.bpda import BPDAWrapper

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

def get_mgrid(sidelen, dim=2):
    '''Generates a flattened grid of (x,y,...) coordinates in a range of -1 to 1.'''
    tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen)])
    mgrid = torch.stack(torch.meshgrid(*tensors), dim=-1)
    return mgrid.reshape(-1, dim)

class Pipeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.get_inr = None
        self.encoder = None
        self.classifier = None
        self.surrogate = None
        self.img_emb = BPDAWrapper(self.get_inr, forwardsub=self.surrogate)

    def forward(self, x):
        emb = self.img_emb(x)
        return self.classifier(emb)