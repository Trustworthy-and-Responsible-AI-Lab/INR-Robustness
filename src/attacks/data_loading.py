"""Data loader builders for attack evaluation pipelines."""

import os
from typing import Optional

from torch.utils.data import DataLoader

from basemodels.utils.nfn.data_utils import (
    PerturbedDataset,
    SirenAndOriginalDataset,
)


def build_original_and_inr_loader(
    siren_path: str,
    inr_prefix: str,
    base_path: str,
    dataset_name: str,
) -> DataLoader:
    """Build a DataLoader over original images paired with their INR weights.

    Parameters
    ----------
    siren_path : str
        Path to directory containing SIREN/FFN weight files.
    inr_prefix : str
        Filename prefix used for INR weight files (e.g. ``"randinit_smaller"``
        or ``"ffn"``).
    base_path : str
        Root data directory that contains the ``raw/`` sub-folder.
    dataset_name : str
        Dataset identifier (``"cifar"`` or ``"mnist"``).
    """
    dset = SirenAndOriginalDataset(
        siren_path=siren_path,
        siren_prefix=inr_prefix,
        data_path=os.path.join(base_path, "raw"),
        split="test",
        split_points=[45000, 50000] if dataset_name == "cifar" else [55000, 60000],
    )
    return DataLoader(dset, batch_size=64, shuffle=False, num_workers=8, drop_last=False)


def build_original_and_inr_and_embedding_loader(
    siren_path: str,
    inr_prefix: str,
    base_path: str,
    victim_model: str,
    dataset_name: str,
    attack_type: str,
) -> DataLoader:
    """Build a DataLoader that yields original images, INR weights, and
    embeddings together with adversarial counterparts.

    Parameters
    ----------
    siren_path : str
        Path to directory containing SIREN/FFN weight files.
    inr_prefix : str
        Filename prefix used for INR weight files.
    base_path : str
        Root data directory.
    victim_model : str
        Victim model identifier (e.g. ``"nft"``).
    dataset_name : str
        Dataset identifier (``"cifar"`` or ``"mnist"``).
    attack_type : str
        Attack type string used to locate adversarial artefacts on disk.
    """
    embedding_path = (
        os.path.join(base_path, "basemodels", victim_model, dataset_name, "inr2array", "embeddings.pt")
        if victim_model == "nft"
        else None
    )
    x_adv_path = os.path.join(base_path, "attacks", attack_type, dataset_name, "x_adv_0.6.pt")
    inr_adv_path = os.path.join(base_path, "attacks", attack_type, dataset_name, "inr_adv_0.6")

    dset = PerturbedDataset(
        siren_path=siren_path,
        siren_prefix=inr_prefix,
        data_path=os.path.join(base_path, "raw"),
        embedding_path=embedding_path,
        split="test",
        split_points=[45000, 50000] if dataset_name == "cifar" else [55000, 60000],
        x_adv_path=x_adv_path,
        inr_adv_path=inr_adv_path,
    )
    return DataLoader(dset, batch_size=64, shuffle=False, num_workers=8, drop_last=False)


def build_perturbed_loader(
    dataset_name: str,
    x_adv_path: str,
    inr_adv_dir: str,
    base_path: str,
    inr_prefix: str,
    self_dataset_name: str,
    custom_siren_path: Optional[str] = None,
    embedding_path: Optional[str] = None,
    inr_adv_prefix: Optional[str] = None,
) -> DataLoader:
    """Build a DataLoader backed by ``PerturbedDataset``.

    Returns tuples of
    ``(x, inr, embedding, y, x_adv, inr_adv)`` compatible with
    ``_evaluate_on_perturbed_dataset``.

    Parameters
    ----------
    dataset_name : str
        Dataset identifier for the *loader* (may differ from the one used
        when the ``Attacks`` object was created).
    x_adv_path : str
        Path to the adversarial image tensor file.
    inr_adv_dir : str
        Directory containing adversarial INR weight files.
    base_path : str
        Root data directory.
    inr_prefix : str
        Filename prefix used for *clean* INR weight files.
    self_dataset_name : str
        The dataset name stored on the ``Attacks`` instance (used to decide
        whether *custom_siren_path* applies).
    custom_siren_path : str, optional
        If set and *dataset_name* equals *self_dataset_name*, this path is
        used instead of the default SIREN directory.
    embedding_path : str, optional
        Path to pre-computed embeddings (required for NFT models).
    inr_adv_prefix : str, optional
        Prefix for adversarial INR files.  Defaults to ``"inr_adv"``.
    """
    # Use custom siren path if set, otherwise use default
    if custom_siren_path and dataset_name == self_dataset_name:
        siren_path = custom_siren_path
    else:
        siren_path = os.path.join(base_path, "sirens", f"siren_{dataset_name}_wts")
    if inr_adv_prefix is None:
        inr_adv_prefix = "inr_adv"

    dset = PerturbedDataset(
        siren_path=siren_path,
        siren_prefix=inr_prefix,
        data_path=os.path.join(base_path, "raw"),
        embedding_path=embedding_path,
        split="test",  # Adversarial samples are generated only for test set
        split_points=[45000, 50000] if dataset_name == "cifar" else [55000, 60000],
        x_adv_path=x_adv_path,
        inr_adv_path=inr_adv_dir,
        inr_adv_prefix=inr_adv_prefix,
    )
    return DataLoader(dset, batch_size=128, shuffle=False, num_workers=8, drop_last=False)
