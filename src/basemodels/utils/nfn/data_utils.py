import typing
import glob
import re
import random
import os
from typing import Any

import numpy as np
import pandas as pd
from torch.utils.data import Dataset, Dataset, ConcatDataset, Subset, Sampler
import torch
from torchvision import transforms
from torchvision.datasets import MNIST, CIFAR10, FashionMNIST
import pandas as pd
import PIL.Image as Image
from .nfn.common import state_dict_to_tensors


def cycle(loader):
    while True:
        for blah in loader:
            yield blah


class StatTracker:
    def __init__(self):
        self.sum, self.sq_sum, self.count = 0, 0, 0

    def update(self, x: torch.Tensor):
        # x is a tensor of shape (batch_size, ...)
        self.sum += x.sum(dim=0)
        self.sq_sum += (x ** 2).sum(dim=0)
        self.count += x.shape[0]

    def get_mean_std(self):
        mean = self.sum / self.count
        std = torch.sqrt(self.sq_sum / self.count - mean ** 2)
        return mean, std

    
def compute_mean_std(loader, max_batches=None):
    w_trackers, b_trackers = None, None
    i = 0
    for params, *_ in loader:
        if max_batches is not None and i >= max_batches:
            break
        weights, bias = params
        if w_trackers is None:
            w_trackers = [StatTracker() for _ in weights]
            b_trackers = [StatTracker() for _ in bias]
        for w, w_tracker in zip(weights, w_trackers): w_tracker.update(w)
        for b, b_tracker in zip(bias, b_trackers): b_tracker.update(b)
        i += 1
    w_stats = [w_tracker.get_mean_std() for w_tracker in w_trackers]
    b_stats = [b_tracker.get_mean_std() for b_tracker in b_trackers]
    return w_stats, b_stats


class ZooDataset(Dataset):
    def __init__(self, data_path, mode, idcs_file=None):
        data = np.load(os.path.join(data_path, "weights.npy"))
        # Hardcoded shuffle order for consistent test set.
        shuffled_idcs = pd.read_csv(idcs_file, header=None).values.flatten()
        data = data[shuffled_idcs]
        metrics = pd.read_csv(os.path.join(data_path, "metrics.csv.gz"), compression='gzip')
        metrics = metrics.iloc[shuffled_idcs]
        self.layout = pd.read_csv(os.path.join(data_path, "layout.csv"))
        # filter to final-stage weights ("step" == 86 in metrics)
        isfinal = metrics["step"] == 86
        metrics = metrics[isfinal]
        data = data[isfinal]
        assert np.isfinite(data).all()

        metrics.index = np.arange(0, len(metrics))
        idcs = self._split_indices_iid(data)[mode]
        data = data[idcs]
        self.metrics = metrics.iloc[idcs]

        # iterate over rows of layout
        # for each row, get the corresponding weights from data
        self.weights, self.biases = [], []
        for i, row in self.layout.iterrows():
            arr = data[:, row["start_idx"]:row["end_idx"]]
            bs = arr.shape[0]
            arr = arr.reshape((bs, *eval(row["shape"])))
            if row["varname"].endswith("kernel:0"):
                # tf to pytorch ordering
                if arr.ndim == 5:
                    arr = arr.transpose(0, 4, 3, 1, 2)
                elif arr.ndim == 3:
                    arr = arr.transpose(0, 2, 1)
                self.weights.append(arr)
            elif row["varname"].endswith("bias:0"):
                self.biases.append(arr)
            else:
                raise ValueError(f"varname {row['varname']} not recognized.")

    def _split_indices_iid(self, data):
        splits = {}
        test_split_point = int(0.5 * len(data))
        splits["test"] = list(range(test_split_point, len(data)))

        trainval_idcs = list(range(test_split_point))
        val_point = int(0.8 * len(trainval_idcs))
        # use local seed to ensure consistent train/val split
        rng = random.Random(0)
        rng.shuffle(trainval_idcs)
        splits["train"] = trainval_idcs[:val_point]
        splits["val"] = trainval_idcs[val_point:]
        return splits

    def __len__(self):
        return self.weights[0].shape[0]

    def __getitem__(self, idx):
        # insert a channel dim
        weights = tuple(w[idx][None] for w in self.weights)
        biases = tuple(b[idx][None] for b in self.biases)
        return (weights, biases), self.metrics.iloc[idx].test_accuracy.item()


class SirenDataset(Dataset):
    """Dataset for INR weights (supports both SIREN and FFN).

    Both SIREN and FFN use the same format: individual .pth files organized by label directories.
    """
    def __init__(
        self,
        siren_path,
        siren_prefix="init_pool",
        split="all",
        split_points: typing.Tuple[int, int] = None,
        data_path=None,
        inr_type: str = "siren",
        extra_aug=0,
    ):
        idx_pattern = r"net(\d+)\.pth"
        label_pattern = r"_(\d)s"
        self.idx_to_path = {}
        self.idx_to_label = {}
        self.inr_type = inr_type
        self.idx_to_original_idx = {}  

        for p in glob.glob(os.path.join(siren_path, f"{siren_prefix}_[0-9]s/*.pth")):
            idx = int(re.search(idx_pattern, p).group(1))
            self.idx_to_path[idx] = p
            label = int(re.search(label_pattern, p).group(1))
            self.idx_to_label[idx] = label
            self.idx_to_original_idx[idx] = idx  

        self.original_size = len(self.idx_to_path)  # 추가

        if split == "all":
            self.idcs = list(range(len(self.idx_to_path)))
        else:
            val_point, test_point = split_points
            self.idcs = {
                "train": list(range(val_point)),
                "val": list(range(val_point, test_point)),
                "test": list(range(test_point, len(self.idx_to_path))),
            }[split]

        if extra_aug > 0 and split == "train":
            for aug_i in range(extra_aug):
                for p in glob.glob(os.path.join(siren_path, f"{siren_prefix}_aug{aug_i}_[0-9]s/*.pth")):
                    idx = int(re.search(idx_pattern, p).group(1))
                    if idx < val_point:
                        new_idx = idx + self.original_size * (aug_i + 1)
                        self.idx_to_path[new_idx] = p
                        label = int(re.search(label_pattern, p).group(1))
                        self.idx_to_label[new_idx] = label
                        self.idx_to_original_idx[new_idx] = idx  # 원본 idx 저장
                        self.idcs.append(new_idx)

    def __getitem__(self, idx):
        data_idx = self.idcs[idx]

        with open(self.idx_to_path[data_idx], "rb") as f:
            sd = torch.load(f, weights_only=False, map_location="cpu")
        if 'label' in sd.keys():
            del sd['label']
        weights, biases = state_dict_to_tensors(sd['params'])
        init_weights, init_biases = state_dict_to_tensors(sd['init'])
        label = self.idx_to_label[data_idx]

        return (weights, biases), (init_weights, init_biases), label

    def __len__(self):
        return len(self.idcs)


    def get_original_idx(self, idx):
        """dataset idx -> 원본 이미지 idx"""
        data_idx = self.idcs[idx]
        return self.idx_to_original_idx[data_idx]


DEF_TFM = transforms.Compose([transforms.ToTensor(), transforms.Normalize(torch.Tensor([0.5]), torch.Tensor([0.5]))])
class SirenAndOriginalDataset(Dataset):
    """INR weights paired with original images (supports both SIREN and FFN)."""
    def __init__(
        self,
        siren_path,
        siren_prefix,
        data_path,
        split="all",
        data_tfm=DEF_TFM,
        split_points=None,
        data_type=None,
        inr_type: str = "siren",
        extra_aug=0,  # 추가

    ):
        self.siren_dset = SirenDataset(siren_path, 
                                  split=split, 
                                  siren_prefix=siren_prefix, 
                                  inr_type=inr_type,
                                split_points=split_points,
                                  extra_aug=extra_aug)


        if "mnist" in siren_path:
            self.data_type = "mnist"
            print("Loading MNIST")
            MNIST_train = MNIST(data_path, transform=data_tfm, train=True, download=True)
            MNIST_test = MNIST(data_path, transform=data_tfm, train=False, download=True)
            self.dset = ConcatDataset([MNIST_train, MNIST_test])
        elif "fashion" in siren_path:
            self.data_type = "fashion"
            print("Loading FashionMNIST")
            fMNIST_train = FashionMNIST(data_path, transform=data_tfm, train=True, download=True)
            fMNIST_test = FashionMNIST(data_path, transform=data_tfm, train=False, download=True)
            self.dset = ConcatDataset([fMNIST_train, fMNIST_test])
        else:
            self.data_type = "cifar"
            print("Loading CIFAR10")
            CIFAR_train = CIFAR10(data_path, transform=data_tfm, train=True, download=True)
            CIFAR_test = CIFAR10(data_path, transform=data_tfm, train=False, download=True)
            self.dset = ConcatDataset([CIFAR_train, CIFAR_test])
            
        # if split == "all":
        #     idcs = list(range(len(siren_dset)))
        # else:
        #     val_point, test_point = split_points
        #     idcs = {
        #         "train": list(range(val_point)),
        #         "val": list(range(val_point, test_point)),
        #         "test": list(range(test_point, len(siren_dset))),
        #     }[split]
        # self.siren_dset = Subset(siren_dset, idcs)
        # self.dset = Subset(dset, idcs)

    def __len__(self):
        return len(self.siren_dset)

    def __getitem__(self, idx):
        params, init_params, siren_label = self.siren_dset[idx]
        original_idx = self.siren_dset.get_original_idx(idx)  # 원본 이미지 idx
        img, data_label = self.dset[original_idx]
        # img, data_label = self.dset[idx]
        assert siren_label == data_label
        return params, init_params, img, siren_label

# DEF_TFM = transforms.Compose([transforms.ToTensor(), transforms.Normalize(torch.Tensor([0.5]), torch.Tensor([0.5]))])
        
class SirenOriginalAndEmbeddingDataset(Dataset):
    def __init__(
        self,
        siren_path,
        siren_prefix,
        data_path,
        embedding_path,
        split="all",
        data_tfm=DEF_TFM,
        split_points=None,
    ):  
        siren_dset = SirenDataset(siren_path, split="all", siren_prefix=siren_prefix)
        embedding_dset = torch.load(embedding_path, weights_only=False)
        # split_points = embedding_dset["split_points"]

        if "mnist" in siren_path:
            self.data_type = "mnist"
            print("Loading MNIST")
            MNIST_train = MNIST(data_path, transform=data_tfm, train=True, download=True)
            MNIST_test = MNIST(data_path, transform=data_tfm, train=False, download=True)
            dset = ConcatDataset([MNIST_train, MNIST_test])
        elif "fashion" in siren_path:
            self.data_type = "fashion"
            print("Loading FashionMNIST")
            fMNIST_train = FashionMNIST(data_path, transform=data_tfm, train=True, download=True)
            fMNIST_test = FashionMNIST(data_path, transform=data_tfm, train=False, download=True)
            dset = ConcatDataset([fMNIST_train, fMNIST_test])
        else:
            self.data_type = "cifar"
            print("Loading CIFAR10")
            CIFAR_train = CIFAR10(data_path, transform=data_tfm, train=True, download=True)
            CIFAR_test = CIFAR10(data_path, transform=data_tfm, train=False, download=True)
            dset = ConcatDataset([CIFAR_train, CIFAR_test])
            
        if split == "all":
            idcs = list(range(len(siren_dset)))
        else:
            val_point, test_point = split_points
            idcs = {
                "train": list(range(val_point)),
                "val": list(range(val_point, test_point)),
                "test": list(range(test_point, len(siren_dset))),
            }[split]
        # 초기 서브셋(이후 공통 idcs로 다시 설정)
        self.siren_dset = Subset(siren_dset, idcs)
        self.embedding_dset = Subset(embedding_dset["embeddings"], idcs)
        self.dset = Subset(dset, idcs)

    def __len__(self):
        return len(self.dset)

    def __getitem__(self, idx):
        params, init_params, siren_label = self.siren_dset[idx]
        img, data_label = self.dset[idx]
        embedding = self.embedding_dset[idx]
        assert siren_label == data_label
        return params, init_params, img, embedding, data_label

class PerturbedSirenDataset(Dataset):
    def __init__(
        self,
        inr_adv_path,
        inr_adv_prefix='inr_adv'
    ):
        idx_pattern = rf"{re.escape(inr_adv_prefix)}_(\d+)\.pt"
        self.perturbed_idx_to_path = {}
        for perturbed_siren_path in glob.glob(os.path.join(inr_adv_path, f"{inr_adv_prefix}_*.pt")):
            m = re.search(idx_pattern, os.path.basename(perturbed_siren_path))  # 파일명만 매칭 권장
            if m is None:
                continue    
            idx = int(m.group(1))
            self.perturbed_idx_to_path[idx] = perturbed_siren_path
        # assert len(self.perturbed_idx_to_path) == len(self.idcs)
        
    def __getitem__(self, idx):
        with open(self.perturbed_idx_to_path[idx], "rb") as f:
            sd = torch.load(f, weights_only=False, map_location="cpu")
        if 'label' in sd.keys():
            del sd['label']
        weights, biases = state_dict_to_tensors(sd['params'])
        init_weights, init_biases = state_dict_to_tensors(sd['init'])
        return (weights, biases), (init_weights, init_biases)

    def __len__(self):
        return len(self.perturbed_idx_to_path)


class PerturbedDataset(Dataset):
    def __init__(self, 
                siren_path,
                siren_prefix,
                data_path,
                embedding_path,
                x_adv_path, 
                inr_adv_path, 
                split="all",
                data_tfm=DEF_TFM,
                split_points=None,
                inr_adv_prefix='inr_adv',
                extra_aug=0
            ):
        siren_dset = SirenDataset(siren_path, split="all", siren_prefix=siren_prefix)
        perturbed_dset = PerturbedSirenDataset(inr_adv_path, inr_adv_prefix)
        if embedding_path:
            embedding_dset = torch.load(embedding_path, weights_only=False) 
            embed_split_points = embedding_dset["split_points"]

        # if split == 'test':
        #     embedding_dset = embedding_dset[split_points[1]:]
        if "mnist" in siren_path:
            self.data_type = "mnist"
            print("Loading MNIST")
            MNIST_train = MNIST(data_path, transform=data_tfm, train=True, download=True)
            MNIST_test = MNIST(data_path, transform=data_tfm, train=False, download=True)
            dset = ConcatDataset([MNIST_train, MNIST_test])
        elif "fashion" in siren_path:
            self.data_type = "fashion"
            print("Loading FashionMNIST")
            fMNIST_train = FashionMNIST(data_path, transform=data_tfm, train=True, download=True)
            fMNIST_test = FashionMNIST(data_path, transform=data_tfm, train=False, download=True)
            dset = ConcatDataset([fMNIST_train, fMNIST_test])
        else:
            self.data_type = "cifar"
            print("Loading CIFAR10")
            CIFAR_train = CIFAR10(data_path, transform=data_tfm, train=True, download=True)
            CIFAR_test = CIFAR10(data_path, transform=data_tfm, train=False, download=True)
            dset = ConcatDataset([CIFAR_train, CIFAR_test])
            
        if split == "all":
            idcs = list(range(len(siren_dset)))
        else:
            val_point, test_point = split_points
            idcs = {
                "train": list(range(val_point)),
                "val": list(range(val_point, test_point)),
                "test": list(range(test_point, len(siren_dset))),
            }[split]

            if embedding_path:
                val_point, test_point = embed_split_points
                embed_idcs = {
                    "train": list(range(val_point)),
                    "val": list(range(val_point, test_point)),
                    "test": list(range(test_point, len(siren_dset))),
                }[split]

        self.siren_dset = Subset(siren_dset, idcs)
        if embedding_path:
            self.embedding_dset = Subset(embedding_dset["embeddings"], embed_idcs)
        else:   
            self.embedding_dset = None
        self.dset = Subset[Any](dset, idcs)

        # x_advs 로드 (원본 기준 인덱스로 정렬되어 있다고 가정)
        x_advs = torch.load(x_adv_path, weights_only=False, map_location="cpu")
        self.x_advs_dset = Subset[Any](x_advs, range(len(x_advs)))
        self.perturbed_dset = Subset(perturbed_dset, range(len(perturbed_dset)))

        # inr_adv 파일 인덱스 매핑 만들기
        # idx_pattern = rf"{re.escape(inr_adv_prefix)}_(\d+)\.pt"
        # self.perturbed_idx_to_path = {}
        # for perturbed_siren_path in glob.glob(os.path.join(inr_adv_path, f"{inr_adv_prefix}_*.pt")):
        #     m = re.search(idx_pattern, os.path.basename(perturbed_siren_path))  # 파일명만 매칭 권장
        #     if m is None:
        #         continue    
        #     idx = int(m.group(1))
        #     self.perturbed_idx_to_path[idx] = perturbed_siren_path
        assert len(self.siren_dset) == len(self.dset) == len(self.x_advs_dset) == len(self.perturbed_dset)
        if self.embedding_dset is not None:
            assert len(self.embedding_dset) == len(self.siren_dset)

    def __len__(self):
        return len(self.siren_dset)

    def __getitem__(self, idx):
        # 현재 서브셋은 이미 공통 idcs로 구성되어 있으므로 idx로 접근
        params, init_params, siren_label = self.siren_dset[idx]
        img, data_label = self.dset[idx]
        embedding = self.embedding_dset[idx] if self.embedding_dset is not None else torch.zeros(16, 256)
        x_adv = self.x_advs_dset[idx]
        perturbed, init_perturbed = self.perturbed_dset[idx]
        # requires_grad 방지 및 타입 정규화
        # if isinstance(params, tuple) and len(params) == 2:
        #     w_tuple, b_tuple = params
        #     w_tuple = tuple(torch.as_tensor(w).detach().clone().requires_grad_(False) for w in w_tuple)
        #     b_tuple = tuple(torch.as_tensor(b).detach().clone().requires_grad_(False) for b in b_tuple)
        #     params = (w_tuple, b_tuple)
        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img).float()
        if isinstance(img, torch.Tensor):
            img = img.detach().clone().requires_grad_(False)
        if embedding is not None and isinstance(embedding, np.ndarray):
            embedding = torch.from_numpy(embedding).float()
        if embedding is not None and isinstance(embedding, torch.Tensor):
            embedding = embedding.detach().clone().requires_grad_(False)
        if isinstance(x_adv, np.ndarray):
            x_adv = torch.from_numpy(x_adv).float()
        if isinstance(x_adv, torch.Tensor):
            x_adv = x_adv.detach().clone().requires_grad_(False)

        # with open(self.perturbed_idx_to_path[idx], "rb") as f:
        #     sd = torch.load(f, weights_only=False, map_location="cpu")
        # if 'label' in sd.keys():
        #     del sd['label']
        # weights, biases = state_dict_to_tensors(sd)

        assert siren_label == data_label, f"label mismatch at idx {idx}: {siren_label} != {data_label}"
        return img, params, init_params, embedding, data_label, x_adv, perturbed, init_perturbed



class AlignedSampler(Sampler):
    def __init__(self, data_source, samples_per_dset):
        """Assumes data_source is a concatenation of N datasets, each of size samples_per_dset."""
        self.data_source = data_source
        assert len(self.data_source) % samples_per_dset == 0, "Dataset size must be divisible by samples_per_dset."
        self.num_dsets = len(self.data_source) // samples_per_dset
        self.samples_per_dset = samples_per_dset

    def __iter__(self):
        example_indices = torch.randperm(self.samples_per_dset).tolist()
        # get the example_indices[i]th example from each dataset, for i in range(samples_per_dset)
        full_indices = []
        for idx in example_indices:
            full_indices.extend([idx + i * self.samples_per_dset for i in range(self.num_dsets)])
        yield from full_indices

    def __len__(self):
        return len(self.data_source)



def combine_images_side_by_side(image1, image2, image3, if_norm=True):
    """
    Combine three PIL Image objects into one, side by side.

    Parameters:
    - image1: PIL Image object.
    - image2: PIL Image object.
    - image3: PIL Image object.

    Returns:
    - A new PIL Image object containing the three images side by side.
    """
    if if_norm:
        image1 = (image1 + 1) / 2
        image2 = (image2 + 1) / 2
        image3 = (image3 + 1) / 2
    image1 = (image1 * 255).to(torch.uint8)
    image2 = (image2 * 255).to(torch.uint8)
    image3 = (image3 * 255).to(torch.uint8)

    # Calculate the total width and the maximum height
    total_width = image1.width + image2.width + image3.width
    max_height = max(image1.height, image2.height, image3.height)

    # Create a new image with the calculated dimensions
    combined_image = Image.new('RGB', (total_width, max_height))

    # Paste the images into the new image
    combined_image.paste(image1, (0, 0))
    combined_image.paste(image2, (image1.width, 0))
    combined_image.paste(image3, (image1.width + image2.width, 0))

    return combined_image
