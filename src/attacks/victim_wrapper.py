"""Unified wrapper providing consistent interface across different victim model types."""

from typing import Any, Dict

import torch
from torch import nn

from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures
from attacks.utils import wsfeat_to_dws
from attacks.scalegmn_utils import wsfeat_to_pyg_batch, get_scalegmn_batch_params


class VictimWrapper(nn.Module):
    """
    Unified wrapper for victim models that takes INR weights and returns logits.

    This wrapper provides a consistent interface for different victim models:
    - NFT: INR -> nfnet.encode() -> embedding -> clf -> logits
    - NFN: INR -> nfnet -> logits
    - DWS: INR (converted) -> dws -> logits
    - ScaleGMN: INR (converted to PyG) -> scalegmn -> logits
    - INR2Vec: INR -> encoder -> embedding -> clf -> logits
    """

    def __init__(self, model_type: str, model_dict: Dict[str, Any], device: str = "cuda"):
        """
        Initialize the victim wrapper.

        Args:
            model_type: One of 'nft', 'nfn', 'dws', 'scalegmn', 'inr2vec'
            model_dict: Dictionary containing loaded model(s) and config
            device: Device to use
        """
        super().__init__()
        self.model_type = model_type
        self.device = device

        if model_type == "nft":
            self.nfnet = model_dict["nfnet"]  # AutoEncoder for INR -> embedding
            self.clf = model_dict["clf"]  # TransformerClassifier for embedding -> logits
        elif model_type == "nfn":
            self.nfnet = model_dict["nfnet"]  # InvariantNFN for INR -> logits
        elif model_type == "dws":
            self.dws = model_dict["dws"]  # DWSModelForClassification
            self.weight_shapes = model_dict.get("weight_shapes")
            self.bias_shapes = model_dict.get("bias_shapes")
        elif model_type == "scalegmn":
            self.scalegmn = model_dict["scalegmn"]
            self.config = model_dict.get("config", {})
        elif model_type == "inr2vec":
            self.encoder = model_dict["encoder"]  # INR2Vec Encoder for INR -> embedding
            self.clf = model_dict["classifier"]  # FC classifier for embedding -> logits
            self.hidden_dim = model_dict.get("hidden_dim", 256)  # Embedding dimension
            self.mlp_hidden_dim = model_dict.get("mlp_hidden_dim", 32)  # INR width for matrix conversion
        elif model_type == "mlp":
            self.mlp = model_dict["classifier"]
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

    def forward(self, wsfeat: "WeightSpaceFeatures") -> torch.Tensor:
        """
        Forward pass: INR weights -> logits.

        Args:
            wsfeat: WeightSpaceFeatures containing INR weights and biases

        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        if self.model_type == "nft":
            # NFT: INR -> embedding -> logits
            embedding = self.nfnet.encode(wsfeat)
            batch_size = embedding.shape[0]
            logits = self.clf(embedding.view(batch_size, 16, -1))
            return logits

        elif self.model_type == "nfn":
            # NFN: INR -> logits directly
            logits = self.nfnet(wsfeat)
            return logits
        
        elif self.model_type == "mlp":
            # MLP: INR -> logits directly
            logits = self.mlp(wsfeat)
            return logits

        elif self.model_type == "dws":
            # DWS: Convert WeightSpaceFeatures to DWS format, then classify
            weights_dws, biases_dws = wsfeat_to_dws(wsfeat)
            logits = self.dws((weights_dws, biases_dws))
            return logits

        elif self.model_type == "scalegmn":
            # ScaleGMN: Convert to PyG batch format, then classify
            batch_params = get_scalegmn_batch_params(self.config)
            pyg_batch = wsfeat_to_pyg_batch(wsfeat=wsfeat, **batch_params)
            logits = self.scalegmn(pyg_batch)
            return logits

        elif self.model_type == "inr2vec":
            # INR2Vec: Convert WSFeat to matrix, encode, classify
            from basemodels.inr2vec.image_classification.train_inr2vec import get_mlp_params_as_matrix_from_wsfeat
            # Convert WeightSpaceFeatures to matrix format
            weights = wsfeat.weights
            biases = wsfeat.biases
            batch_size = weights[0].shape[0]
            matrices = []
            for i in range(batch_size):
                w_tuple = tuple(w[i] for w in weights)
                b_tuple = tuple(b[i] for b in biases)
                # Use mlp_hidden_dim (INR width) for matrix conversion, not hidden_dim (embedding dim)
                matrix = get_mlp_params_as_matrix_from_wsfeat(w_tuple, b_tuple, self.mlp_hidden_dim)
                matrices.append(matrix)
            matrices = torch.stack(matrices, dim=0).to(self.device)
            # Encode to embedding
            embedding = self.encoder(matrices)
            # Classify
            logits = self.clf(embedding)
            return logits

        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

    def eval(self):
        """Set all submodels to eval mode."""
        super().eval()
        if self.model_type == "nft":
            self.nfnet.eval()
            self.clf.eval()
        elif self.model_type == "nfn":
            self.nfnet.eval()
        elif self.model_type == "dws":
            self.dws.eval()
        elif self.model_type == "scalegmn":
            self.scalegmn.eval()
        elif self.model_type == "inr2vec":
            self.encoder.eval()
            self.clf.eval()
        elif self.model_type == "mlp":
            self.mlp.eval()
        return self

    def train(self, mode: bool = True):
        """Set all submodels to train mode."""
        super().train(mode)
        if self.model_type == "nft":
            self.nfnet.train(mode)
            self.clf.train(mode)
        elif self.model_type == "nfn":
            self.nfnet.train(mode)
        elif self.model_type == "dws":
            self.dws.train(mode)
        elif self.model_type == "scalegmn":
            self.scalegmn.train(mode)
        elif self.model_type == "inr2vec":
            self.encoder.train(mode)
            self.clf.train(mode)
        return self

    def encode(self, wsfeat: "WeightSpaceFeatures") -> torch.Tensor:
        """
        Encode INR weights to embedding.

        Args:
            wsfeat: WeightSpaceFeatures containing INR weights and biases

        Returns:
            Embedding tensor of shape (batch_size, embedding_dim)
        """
        if self.model_type == "nft":
            # NFT: INR -> embedding (flat)
            embedding = self.nfnet.encode(wsfeat)
            return embedding.view(embedding.shape[0], -1)  # Flatten to (B, 4096)

        elif self.model_type == "inr2vec":
            # INR2Vec: Convert WSFeat to matrix, encode
            from basemodels.inr2vec.image_classification.train_inr2vec import get_mlp_params_as_matrix_from_wsfeat
            weights = wsfeat.weights
            biases = wsfeat.biases
            batch_size = weights[0].shape[0]
            matrices = []
            for i in range(batch_size):
                w_tuple = tuple(w[i] for w in weights)
                b_tuple = tuple(b[i] for b in biases)
                matrix = get_mlp_params_as_matrix_from_wsfeat(w_tuple, b_tuple, self.hidden_dim)
                matrices.append(matrix)
            matrices = torch.stack(matrices, dim=0).to(self.device)
            embedding = self.encoder(matrices)
            return embedding  # (B, embed_dim)

        else:
            raise ValueError(f"encode() not supported for model_type: {self.model_type}")

    def classify_embedding(self, embedding: torch.Tensor) -> torch.Tensor:
        """
        Classify from embedding.

        Args:
            embedding: Flat embedding tensor (batch_size, embedding_dim)

        Returns:
            Logits tensor (batch_size, num_classes)
        """
        if self.model_type == "nft":
            # NFT classifier expects (B, 16, 256)
            batch_size = embedding.shape[0]
            return self.clf(embedding.view(batch_size, 16, -1))

        elif self.model_type == "inr2vec":
            # if input.dim() == 3:
            #     embedding = input.view(input.shape[0], -1)

            return self.clf(embedding)

        else:
            raise ValueError(f"classify_embedding() not supported for model_type: {self.model_type}")

    def get_embedding_dim(self) -> int:
        """
        Get the embedding dimension.

        Returns:
            Embedding dimension (flat)
        """
        if self.model_type == "nft":
            # NFT: 16 * 256 = 4096
            return self.nfnet.encoder[-1].latent_dim * 16

        elif self.model_type == "inr2vec":
            # INR2Vec: embed_dim from encoder
            return self.encoder.embed_dim
        
        else:
            # raise ValueError(f"get_embedding_dim() not supported for model_type: {self.model_type}")
            return None

    def supports_embedding(self) -> bool:
        """Check if this model type supports embedding-based attacks (i2e)."""
        return self.model_type in ("nft", "inr2vec")
