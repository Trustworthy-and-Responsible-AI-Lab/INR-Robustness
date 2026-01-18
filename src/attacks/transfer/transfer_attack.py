import os
import sys
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import warnings

# import hydra
import matplotlib.pyplot as plt
import torch
import torch_geometric
import yaml

from utils.wandb_manager import WandbManager
from utils.path_config import PathConfig

warnings.filterwarnings("ignore")

from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from attacks.utils import DEFAULT_EPS
from attacks.gaussian_perturb.gaussian_attack import infer_eps_linf
from attacks.utils import BatchedINRBuilder
from basemodels.nft import TransformerClassifier
from basemodels.utils.nfn.data_utils import PerturbedDataset
from basemodels.utils.nfn.models import InvariantNFN
from basemodels.utils.nfn.nfn.common import (WeightSpaceFeatures,
                                       network_spec_from_wsfeat)
from basemodels.utils.nfn.train_utils import set_seed
from basemodels.utils.scalegmn.data import dataset
from basemodels.utils.scalegmn.scalegmn.models import ScaleGMN
from basemodels.utils.scalegmn.utils.helpers import (mask_hidden, mask_input,
                                                   overwrite_conf)
from basemodels.utils.scalegmn.utils.setup_arg_parser import setup_arg_parser
from attacks.mwt_e2e_attack import MWT_Pipeline
from basemodels.utils.mwt.meta_sgd import MetaSGD
from basemodels.utils.mwt.siren_model import SirenModel
from basemodels.utils.mwt.tconfig import get_config
from basemodels.utils.mwt.train import build_classifier


def main(data_name, victim_model, attack_type, wandb_manager: Optional[WandbManager] = None, **kwargs):
    """
    Run transfer attack evaluation.

    Additional kwargs for INR ablation studies:
        siren_path: Optional custom siren path
        inr_hidden_layers: Optional INR hidden layers
        inr_hidden_features: Optional INR hidden features
        inr_first_omega_0: Optional INR first omega_0
        inr_config: Optional INRConfig object
    """
    # Extract optional INR config from kwargs
    siren_path = kwargs.pop("siren_path", None)
    inr_config = kwargs.pop("inr_config", None)
    inr_hidden_layers = kwargs.pop("inr_hidden_layers", 1)
    inr_hidden_features = kwargs.pop("inr_hidden_features", 32)
    inr_first_omega_0 = kwargs.pop("inr_first_omega_0", 30.0)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path_config = PathConfig()
    # eps = 0.6 if data_name == "mnist" else 0.06
    eps = DEFAULT_EPS[data_name] * 2

    # Determine siren path (custom or default)
    if siren_path is None:
        siren_path = path_config.get_siren_dir(dataset=data_name, inr_config=inr_config)
    if inr_config is not None or siren_path:
        print(f"Using SIREN path: {siren_path}")
        print(f"INR architecture: depth={inr_hidden_layers}, width={inr_hidden_features}, scale={inr_first_omega_0}")

    if victim_model.startswith("nfn") or victim_model.startswith("nft") or victim_model.startswith("mwt"):
        basemodel_dir = path_config.get_basemodel_dir(model=victim_model, dataset=data_name, inr_config=inr_config)
        embedding_path = os.path.join(basemodel_dir, "inr2array", "embeddings.pt") if victim_model == "nft" else None
        attack_ckpt_dir = path_config.get_attack_checkpoint_dir(
            attack_type=attack_type,
            dataset=data_name,
            victim_model=victim_model,
        )
        perterbed_testset = PerturbedDataset(
                    siren_path=siren_path,
                    siren_prefix="randinit_smaller",
                    data_path=path_config.get_raw_data_dir(),
                    embedding_path=embedding_path,
                    split="test",
                    split_points= [45000, 50000] if data_name == "cifar" else [55000, 60000],
                    x_adv_path=os.path.join(attack_ckpt_dir, f"x_adv_{eps}.pt"),
                    inr_adv_path=attack_ckpt_dir,
                    inr_adv_prefix=f'inr_adv_{eps}'
                    )

        testloader = DataLoader(perterbed_testset, batch_size=64, shuffle=False, num_workers=1, drop_last=False)

    elif victim_model == "scalegmn":
        # Avoid CLI argument conflicts: parse an empty argv for ScaleGMN's parser
        arg_parser = setup_arg_parser()
        args, _ = arg_parser.parse_known_args([])
        args.data_name = data_name

        scalegmn_conf_path = os.path.join(
            path_config.base_path, "src", "basemodels", "scalegmn", "configs", f"{data_name}_cls", "scalegmn.yml"
        )
        conf = yaml.safe_load(open(scalegmn_conf_path))
        conf = overwrite_conf(conf, vars(args))

        extra_aug = conf['data'].pop('extra_aug') if 'extra_aug' in conf['data'] else 0
        equiv_on_hidden = mask_hidden(conf)
        get_first_layer_mask = mask_input(conf)

        conf['data']['dataset'] = data_name
        conf['data']['type'] = "inr_perturbed"
        attack_ckpt_dir = path_config.get_attack_checkpoint_dir(
            attack_type=attack_type,
            dataset=data_name,
            victim_model=victim_model,
        )
        test_set = dataset(conf['data'],
                            split='test',
                            debug=conf["debug"],
                            direction=conf['scalegmn_args']['direction'],
                            equiv_on_hidden=equiv_on_hidden,
                            get_first_layer_mask=get_first_layer_mask,
                            x_adv_path=os.path.join(attack_ckpt_dir, f"x_adv_{eps}.pt"),
                            inr_adv_path=attack_ckpt_dir,
                            inr_adv_prefix=f'inr_adv_{eps}'
                            )

        testloader = torch_geometric.loader.DataLoader(
                                dataset=test_set,
                                batch_size=conf["batch_size"],
                                shuffle=True,
                                num_workers=conf["num_workers"],
                                pin_memory=True,
                            )

    
    # NFT
    if victim_model.startswith("nft"):
        cfg = OmegaConf.load(path_config.get_hydra_config(model="nft", dataset=data_name, subdir="inr2array", inr_config=inr_config))
        spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(testloader))[5]).to("cpu"), set_all_dims=True)
        nfnet = hydra.utils.instantiate(cfg.model, spec, dset_data_type=data_name, compile=False).to("cuda")
        nfnet.load_state_dict(torch.load(path_config.get_inr2array_checkpoint(model="nft", dataset=data_name, inr_config=inr_config), weights_only=False))
        nfnet.eval()

        clf = TransformerClassifier().to("cuda")
        clf.load_state_dict(torch.load(path_config.get_classifier_checkpoint(model="nft", dataset=data_name, inr_config=inr_config), weights_only=False))
        clf.eval()

    # NFN
    elif victim_model.startswith("nfn"):
        cfg = OmegaConf.load(path_config.get_hydra_config(model=victim_model, dataset=data_name, inr_config=inr_config))
        spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(testloader))[5]).to("cpu"), set_all_dims=True)
        nfnet: InvariantNFN = hydra.utils.instantiate(cfg.nfnet, spec).cuda()
        state = torch.load(path_config.get_basemodel_checkpoint(model=victim_model, dataset=data_name, inr_config=inr_config), weights_only=False)
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
        nfnet.load_state_dict(state_dict)
        nfnet.eval()

    elif victim_model.startswith("scalegmn"):
        conf['scalegmn_args']["layer_layout"] = test_set.get_layer_layout()

        net = ScaleGMN(conf['scalegmn_args'])
        state = torch.load(os.path.join(conf['save_dir'], "best.pt"), weights_only=False)
        net.load_state_dict(state)
        net = net.to('cuda')
        net.eval()
    
    elif victim_model.startswith("mwt"):
        # Isolate arg parsing for MWT to avoid conflicts with this script's CLI
        _saved_argv = sys.argv
        try:
            sys.argv = [sys.argv[0]]
            conf = get_config()
        finally:
            sys.argv = _saved_argv
        # Override from outer args for consistency
        conf['dataset'] = data_name
        conf['data_name'] = data_name
        conf['attack_type'] = attack_type
        device = conf['device']
        # data_name = conf['dataset']

        if conf['inner_steps_test'] is None:
            conf['inner_steps_test'] = conf['inner_steps']

        # convert to a dict
        conf['siren_dim'] = [ conf['dim'] ] * conf['siren_depth']
        conf['nfn_channels'] = [conf['dim']] * conf['classifier_depth']
        # conf['command'] = ' '.join(sys.argv)
        conf['is_3d'] = False
        conf['interval_log'] = 64
        conf['interval_preview'] = 512

        conf['class_count'] = 10
        conf['color_channels'] = 3 if data_name == "cifar" else 1
        if conf['epochs'] == 0:
            conf['epochs'] = 10
        conf['omega'] = 10.0

        param_groups_siren = []
        param_groups_cls = []
        is_3d = conf['is_3d']

        # assert this is actual image size
        # CH, CW = dataset_train[0][0].shape[1:] # [C, H, W]
        # assert (H, W) == (CH, CW), f'expected {H}x{W} but got {CH}x{CW}'
        img_size = 32 if data_name == "cifar" else 28
        conf['sample_size'] = int(img_size*img_size * conf['subsample_points'])

        mwt_model_dir = path_config.get_basemodel_dir(model="MWT", dataset=data_name)
        model_path = os.path.join(mwt_model_dir, f"{data_name}_MWT.pt")
        siren_rgb = SirenModel(ch_in=2, 
                                ch_hiddens=conf['siren_dim'], 
                                ch_out=conf['color_channels'], 
                                omega=conf['omega']).to(device)
        param_groups_siren += [ {'params': list(siren_rgb.parameters()), 'lr': conf['lr_siren_rgb']} ]
        PI = siren_rgb.pass_indices.shape[0]
        meta_sgd = MetaSGD(conf, PI).to(device)
        param_groups_siren += [ {'params': list(meta_sgd.parameters()), 'lr': conf['lr_sgd_lrs']} ]
        classifier = build_classifier(conf, device)
        param_groups_cls += [ {'params': list(classifier.parameters()), 'lr': conf['lr_classifier']} ]
        state = torch.load(model_path, map_location="cpu", weights_only=False)

        siren_rgb.load_state_dict(state['siren_rgb'])
        classifier.load_state_dict(state['classifier'])
        meta_sgd.load_state_dict(state['meta_sgd'])

        siren_rgb.eval()
        meta_sgd.eval()
        classifier.eval()   

        # data
        # _, testloader = load_data(data_name)

        model = MWT_Pipeline(conf, siren_rgb, classifier, meta_sgd, device, PI)
        model.eval()
        model.to(device)



    clean_correct, clean_total, adv_correct, adv_total = 0, 0, 0, 0
    sidelen = 32 if data_name == 'cifar' else 28
    c_out = 3 if data_name == 'cifar' else 1
    plot_dir = os.path.join("plots", attack_type, data_name)
    os.makedirs(plot_dir, exist_ok=True)
    builder = BatchedINRBuilder(sidelen=sidelen, hidden_features=inr_hidden_features, hidden_layers=inr_hidden_layers, c_out=c_out, steps=5000, lr=5e-4, amp=True, device=device)
    for i, batch in tqdm(enumerate(testloader)): # params, img, embedding, data_label

        with torch.no_grad():
            if not victim_model.startswith("scalegmn"):
                x, inr, embedding, y, x_adv, inr_adv = batch
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                x_adv = x_adv.to(device, non_blocking=True)
                inr = tuple([[t.to(device) for t in j] for j in inr])
                inr_adv = tuple([[t.to(device) for t in j] for j in inr_adv])
                # inr = inr.to(device, non_blocking=True)
                # inr_adv = inr_adv.to(device, non_blocking=True)
                
                pred_eps_linf = infer_eps_linf(x, x_adv, input_scale='-1,1')['eps_linf_max_pixels']
                print(f"Predicted eps_linf: {pred_eps_linf}")
                if wandb_manager and wandb_manager.is_active:
                    wandb_manager.log({"pred_eps_linf": pred_eps_linf})
                if attack_type == "gaussian":
                    pred_eps_l2 = infer_eps_linf(x, x_adv, input_scale='-1,1')['eps_l2_max_pixels']
                    print(f"Predicted eps_l2_max_pixels: {pred_eps_l2}")
                    if wandb_manager and wandb_manager.is_active:
                        wandb_manager.log({"pred_eps_l2_max_pixels": pred_eps_l2})
            else: 
                x, graph_inr, x_adv, graph_inr_adv, y = batch
                x, x_adv = x.to(device, non_blocking=True), x_adv.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                graph_inr, graph_inr_adv = graph_inr.to(device, non_blocking=True), graph_inr_adv.to(device, non_blocking=True)

            if victim_model.startswith("nfn"):
                # x_wts_and_bs, _ = builder.build_img_to_inr_batched_wts_and_bs(x)
                # clean_logits = nfnet(WeightSpaceFeatures(*x_wts_and_bs))
                clean_logits = nfnet(WeightSpaceFeatures(*inr))

                # x_adv_wts_and_bs, _ = builder.build_img_to_inr_batched_wts_and_bs(x_adv)
                # adv_logits = nfnet(WeightSpaceFeatures(*x_adv_wts_and_bs))
                adv_logits = nfnet(WeightSpaceFeatures(*inr_adv))

            elif victim_model.startswith("nft"):
                # embedding = embedding.to(device, non_blocking=True)
                x_wts_and_bs, state_dicts = builder.build_img_to_inr_batched_wts_and_bs(x)
                x_embedding = builder.build_embeddings_from_state_dicts(state_dicts, nfnet)
                # x_embedding = builder.build_embeddings_from_wts_and_bs(wts_and_bs=x_wts_and_bs, nfnet=nfnet)
                # x_embedding = builder.build_embeddings_from_wts_and_bs(wts_and_bs=inr, nfnet=nfnet)
                clean_logits = clf(x_embedding)

                x_adv_wts_and_bs, state_dicts = builder.build_img_to_inr_batched_wts_and_bs(x_adv)
                x_adv_embedding = builder.build_embeddings_from_state_dicts(state_dicts, nfnet)
                # x_adv_embedding = builder.build_embeddings_from_wts_and_bs(wts_and_bs=x_adv_wts_and_bs, nfnet=nfnet)
                # x_adv_embedding = builder.build_embeddings_from_wts_and_bs(wts_and_bs=inr_adv, nfnet=nfnet)
                adv_logits = clf(x_adv_embedding)

            elif victim_model.startswith("scalegmn"):
                clean_logits = net(graph_inr)
                adv_logits = net(graph_inr_adv)

        if victim_model.startswith("mwt"):
            clean_logits = model(x)
            adv_logits = model(x_adv)

        clean_pred = clean_logits.argmax(dim=1)
        clean_correct += (clean_pred == y).sum().item()
        clean_total += y.numel()
        
        adv_pred = adv_logits.argmax(dim=1)
        adv_correct += (adv_pred == y).sum().item()
        adv_total += y.numel()

        if i % 10 == 1 and not victim_model.startswith("scalegmn"):
            x_recon_imgs = builder.build_img_from_wts_and_bs(wts_and_bs=x_wts_and_bs)
            x_adv_recon_imgs = builder.build_img_from_wts_and_bs(wts_and_bs=x_adv_wts_and_bs)

            # x_recon_imgs = builder.build_img_from_wts_and_bs(wts_and_bs=inr)
            # x_adv_recon_imgs = builder.build_img_from_wts_and_bs(wts_and_bs=inr_adv)
            fig, axes = plt.subplots(4, 4, figsize=(6, 4 * 4))
            for j in range(4):
                x_img = torch.permute(x[j], (1, 2, 0)).detach().cpu()
                x_img = (x_img + 1.0) / 2.0
                x_img = x_img.clamp(0, 1).numpy()

                x_adv_img = torch.permute(x_adv[j], (1, 2, 0)).detach().cpu()
                x_adv_img = (x_adv_img + 1.0) / 2.0
                x_adv_img = x_adv_img.clamp(0, 1).numpy()
                
                axes[j, 0].imshow(x_img)
                axes[j, 1].imshow(x_recon_imgs[j].clamp(0, 1).detach().cpu().numpy())

                axes[j, 2].imshow(x_adv_img)
                axes[j, 3].imshow(x_adv_recon_imgs[j].clamp(0, 1).detach().cpu().numpy())

                axes[j, 0].set_title(f"Clean Original")
                axes[j, 1].set_title("Clean Recon from INR")

                axes[j, 2].set_title("Perturbed Original")
                axes[j, 3].set_title("Perturbed Recon from INR")
                axes[j, 0].axis("off"), axes[j, 1].axis("off"), axes[j, 2].axis("off"), axes[j, 3].axis("off")

            plt.tight_layout()
            plt.savefig(f"{plot_dir}/{victim_model}_{i}_{eps}.png")
            if wandb_manager and wandb_manager.is_active:
                wandb_manager.log_image("images", plt)
            plt.close(fig)

        if wandb_manager and wandb_manager.is_active:
            wandb_manager.log({"batch_clean_acc": clean_correct / max(clean_total,1), "batch_adv_acc": adv_correct / max(adv_total,1)})
        print(f"BATCH {i} | Clean acc: {clean_correct / max(clean_total,1):.4f} | Adv acc: {adv_correct / max(adv_total,1):.4f} ({adv_correct})")

    if wandb_manager and wandb_manager.is_active:
        wandb_manager.log_summary({"final_clean_acc": clean_correct / max(clean_total,1), "final_adv_acc": adv_correct / max(adv_total,1)})
    print(f"Transfer attack — Victim={victim_model} | Dataset={data_name} | Clean acc: {clean_correct / max(clean_total,1):.4f} | Adv acc: {adv_correct / max(adv_total,1):.4f} ({adv_correct})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", type=str, default="cifar")
    parser.add_argument("--victim_model", type=str, default="nfn")
    parser.add_argument("--attack_type", type=str, default="transfer")
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    args = parser.parse_args()

    # Initialize wandb manager for standalone execution (project defaults to INR-Robustness-exp)
    wandb_manager = WandbManager(enabled=args.wandb)
    if args.wandb:
        run_name = wandb_manager.generate_run_name(
            dataset=args.data_name,
            model=args.victim_model,
            attack_type=args.attack_type,
        )
        wandb_manager.init_run(
            name=run_name,
            group=f"{args.attack_type}_attack_{args.data_name}",
            tags=wandb_manager.generate_tags(
                dataset=args.data_name,
                model=args.victim_model,
                attack_type=args.attack_type,
            ),
            config=dict(
                dataset=args.data_name,
                victim_model=args.victim_model,
                attack_type=args.attack_type,
            ),
            job_type="attack",
        )

    try:
        main(args.data_name, args.victim_model, args.attack_type, wandb_manager=wandb_manager)
    finally:
        wandb_manager.finish_run()
