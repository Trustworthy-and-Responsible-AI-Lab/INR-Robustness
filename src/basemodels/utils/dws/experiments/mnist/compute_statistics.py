from argparse import ArgumentParser
from pathlib import Path

import torch

from basemodels.utils.dws.experiments.data import Batch, INRDataset
from basemodels.utils.dws.experiments.utils import common_parser


def compute_stats(data_path: str, save_path: str, batch_size: int = 10000, extra_augs: int = 0):
    train_set = INRDataset(path=data_path, split="train", normalize=False)
    train_loader = torch.utils.data.DataLoader(
        dataset=train_set, batch_size=batch_size, shuffle=True, num_workers=8
    )

    batch: Batch = next(iter(train_loader))
    weights_mean = [w.mean(0) for w in batch.weights]
    weights_std = [w.std(0) for w in batch.weights]
    biases_mean = [w.mean(0) for w in batch.biases]
    biases_std = [w.std(0) for w in batch.biases]

    statistics = {
        "weights": {"mean": weights_mean, "std": weights_std},
        "biases": {"mean": biases_mean, "std": biases_std},
    }

    out_path = Path(save_path)
    # out_path.mkdir(exist_ok=True, parents=True)

    file_name = f"statistics_extra_aug_{extra_augs}.pth" if extra_augs > 0 else "statistics.pth"
    torch.save(statistics, out_path / file_name)


if __name__ == "__main__":
    parser = ArgumentParser("MNIST - generate statistics", parents=[common_parser])
    parser.set_defaults(batch_size=10000, 
                        dataset_name="cifar")
    parser.add_argument("--extra_augs", type=int, default=4, help="number of extra augmentation examples")
    args = parser.parse_args()

    save_path = f"/mnt/data0/jayoung/INR-Robustness/siren-from-me/siren_{args.dataset_name}_wts"
    if args.extra_augs > 0:
        data_path = f"/mnt/data0/jayoung/INR-Robustness/siren-from-me/siren_{args.dataset_name}_wts/splits_extra_aug_{args.extra_augs}.json"
    else:
        data_path = f"/mnt/data0/jayoung/INR-Robustness/siren-from-me/siren_{args.dataset_name}_wts/splits.json"
    # save_path = f"/mnt/data0/jayoung/INR-Robustness/siren-from-dws/mnist-inrs"
    # data_path = f"/mnt/data0/jayoung/INR-Robustness/siren-from-dws/mnist-inrs/mnist_splits.json"

    compute_stats(
        data_path=data_path, save_path=save_path, batch_size=args.batch_size, extra_augs=args.extra_augs
    )
