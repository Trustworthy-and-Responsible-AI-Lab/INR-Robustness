"""Attack method implementations for image, INR, and embedding spaces."""

import os
from typing import Any, Dict, Optional
import math
import torch
from torch import nn
from torch.utils.data import DataLoader
from matplotlib import pyplot as plt
from tqdm import tqdm

from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures
from basemodels.utils.nfn.siren_utils import get_batch_siren
from basemodels.inr2array import AutoEncoder
from basemodels.utils.nfn.data_utils import SirenOriginalAndEmbeddingDataset

from attacks.utils import BatchedINRBuilder, wsfeat_to_dws, DEFAULT_EPS, DEFAULT_EPS_STD, assert_within_eps
# from attacks.surrogate.train_surrogate import I2ISurrogateAttack, surrogate_attack
from attacks.torchattacks.attacks.pgd import PGD
from attacks.torchattacks.attacks.pgdl1 import PGDL1
from attacks.torchattacks.attacks.pgdl2 import PGDL2
from attacks.torchattacks.attacks.pgdwsfeat import PGDWSFeat
from attacks.torchattacks.attacks.pgdembedding import PGDEmbedding, compute_embedding_stats
from attacks.scalegmn_utils import ScaleGMNINRWrapper, wsfeat_to_pyg_batch, get_scalegmn_batch_params
from attacks.model_loading import load_victim_model, NFTINRWrapper, DWSINRWrapper, INR2VecWrapper, load_testloader

PGD_MAP = {"linf": PGD,
            "l2": PGDL2,
            "l1": PGDL1,
            "inr": PGDWSFeat,
            "embedding": PGDEmbedding,}

def get_target_eps(norm, eps, dataset_name):
    sidelen = 32 if dataset_name == "cifar" else 28
    c_out = 3 if dataset_name == "cifar" else 1
    
    if norm == 'l2':
        target_eps = math.sqrt(sidelen * sidelen * c_out) * eps
    elif norm == 'l1':
        target_eps = sidelen * sidelen * c_out * eps
    elif norm == 'linf':
        target_eps = eps

    return target_eps

def run_evaluate_classifiers(
        device='cuda', 
        **kwargs):
    # Load victim
    victim = kwargs["victim_wrapped"]
    victim.eval()

    # Load testset loader
    _, _, testloader = kwargs['dataloader']

    clean_correct, total = 0, 0

    for i, (inrs, init_params, imgs, labels) in tqdm(enumerate(testloader)):
        with torch.no_grad():
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            wsfeat = WeightSpaceFeatures(*inrs).to(device)
            clean_pred = victim(wsfeat).argmax(dim=1)
            clean_correct += (clean_pred == labels).sum().item()

            total += labels.numel()
    final_clean_acc = clean_correct / max(total, 1)

    return {
        "cls_acc": final_clean_acc,
    }

def run_pgd(
        dataset_name,
        device='cuda', 
        save_intermediate_results=False,
        **kwargs):
    # Load victim
    victim = kwargs["victim_wrapped"]
    victim.eval()

    # Load testset loader
    _, _, testloader = kwargs['dataloader']

    # Load surrogate
    surrogate = kwargs['surrogate'] 
    surrogate.eval()

    # Set PGD
    eps = kwargs.get("eps", DEFAULT_EPS[dataset_name])
    steps = kwargs.get("steps", 100)
    norm = kwargs.get("norm", "linf")
    n_restarts = kwargs.get("n_restarts", 5)

    eps_scaled = eps * 2  # for [-1, 1] range
    target_eps = get_target_eps(norm, eps_scaled, dataset_name)
    gamma = 2 * target_eps / steps

    attack = PGD_MAP[norm](model=surrogate,
                eps=target_eps,
                alpha=gamma,
                steps=steps,
                img_scale=[-1, 1]
                )

    # Set builder
    builder = kwargs['builder']
    clean_correct, adv_correct, total = 0, 0, 0

    print(f"PGD attack initialized with eps={eps}, alpha={gamma}, steps={steps}, norm={norm}, n_restarts={n_restarts}")
    if save_intermediate_results:
        total_adv_samples = []
    for i, (inrs, init_params, imgs, labels) in tqdm(enumerate(testloader)):
        with torch.no_grad():
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

        # Multi-restart PGD: run n_restarts times, keep per-sample worst case
        best_adv_imgs = imgs.clone()
        best_loss = torch.full((imgs.shape[0],), -float('inf'), device=device)

        for _ in range(n_restarts):
            with torch.enable_grad():
                adv_imgs_r = attack(imgs, labels)
            with torch.no_grad():
                per_sample_loss = nn.CrossEntropyLoss(reduction='none')(
                    surrogate(adv_imgs_r), labels
                )
            update_mask = per_sample_loss > best_loss
            best_adv_imgs = torch.where(update_mask.view(-1, 1, 1, 1), adv_imgs_r, best_adv_imgs)
            best_loss = torch.where(update_mask, per_sample_loss, best_loss)

        adv_imgs = best_adv_imgs
        with torch.no_grad():
            report, stats, arrays = assert_within_eps(imgs, adv_imgs, target_eps, norm=norm)
            print("projection check:", report)

            # Clean accuracy
            wts_and_bs, _ = builder.build_wts_and_bs_from_img(imgs, WeightSpaceFeatures(*init_params))
            wsfeat = WeightSpaceFeatures(*wts_and_bs).to(device)
            clean_pred = victim(wsfeat).argmax(dim=1)
            clean_correct += (clean_pred == labels).sum().item()

            # Adversarial accuracy
            wts_and_bs_adv, _ = builder.build_wts_and_bs_from_img(adv_imgs, WeightSpaceFeatures(*init_params))
            adv_wsfeat = WeightSpaceFeatures(*wts_and_bs_adv).to(device)
            adv_pred = victim(adv_wsfeat).argmax(dim=1)
            adv_correct += (adv_pred == labels).sum().item()

            total += labels.numel()
        if save_intermediate_results:
            total_adv_samples.append({"clean_img": imgs.cpu(), "adv_img": adv_imgs.cpu(), "clean_wsfeat": wts_and_bs, "adv_wsfeat": wts_and_bs_adv, "label": labels.cpu()})

        # Visualization every 10 batches
        if i % 10 == 1:
            builder.visualize_reconstruction(wts_and_bs=wsfeat, wts_and_bs_adv=adv_wsfeat, x=imgs, x_adv=adv_imgs, eps=target_eps, steps=steps, norm=norm, plot_dir=kwargs['exp_plot_path'], object="Perturbed", title=f"attack_{i}")
        print(
            f"BATCH {i} | Clean acc: {clean_correct / max(total, 1):.4f} | "
            f"Adv acc: {adv_correct / max(total, 1):.4f} ({adv_correct})"
        )
    if save_intermediate_results:
        torch.save(total_adv_samples, os.path.join(kwargs['path_config'].base_path, "attack_intermediate_results.pt"))

    final_clean_acc = clean_correct / max(total, 1)
    final_adv_acc = adv_correct / max(total, 1)

    return {
        "clean_acc": final_clean_acc,
        "adv_acc": final_adv_acc,
        "total": total
    }


def run_pgd_against_surrogate(
        dataset_name,
        device='cuda', 
        save_intermediate_results=False,
        **kwargs):
    
    if save_intermediate_results:
        from attacks.hypernet.hypernet_attack import convert_to_state_dicts
        from basemodels.utils.nfn.nfn.common import state_dict_to_tensors
        from torch.utils.data import default_collate

        def get_hypernet_prediction(img):
            inr, _ = surrogate.surrogate.get_hypo_net_weights({'img_sparse': img})
            hypo_params_state_dicts = convert_to_state_dicts(inr)
            wts_and_bs = [state_dict_to_tensors(sd) for sd in hypo_params_state_dicts]
            wts_and_bs = default_collate(wts_and_bs)
            return wts_and_bs

    # Load victim
    victim = kwargs["victim_wrapped"]
    victim.eval()

    # Load testset loader
    _, _, testloader = kwargs['dataloader']

    # Load surrogate
    surrogate = kwargs['surrogate'] 
    surrogate.eval()

    # Set PGD
    eps = kwargs.get("eps", DEFAULT_EPS[dataset_name])
    steps = kwargs.get("steps", 100)
    norm = kwargs.get("norm", "linf")
    n_restarts = kwargs.get("n_restarts", 5)

    eps_scaled = eps * 2  # for [-1, 1] range
    target_eps = get_target_eps(norm, eps_scaled, dataset_name)
    gamma = 2 * target_eps / steps

    attack = PGD_MAP[norm](model=surrogate,
                eps=target_eps,
                alpha=gamma,
                steps=steps,
                img_scale=[-1, 1]
                )

    clean_correct, adv_correct, total = 0, 0, 0

    print(f"PGD attack initialized with eps={eps}, alpha={gamma}, steps={steps}, norm={norm}, n_restarts={n_restarts}")
    if save_intermediate_results:
        res = []
    for i, (inrs, init_params, imgs, labels) in tqdm(enumerate(testloader)):
        with torch.no_grad():
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

        # Multi-restart PGD: run n_restarts times, keep per-sample worst case
        best_adv_imgs = imgs.clone()
        best_loss = torch.full((imgs.shape[0],), -float('inf'), device=device)

        for _ in range(n_restarts):
            with torch.enable_grad():
                adv_imgs_r = attack(imgs, labels)
            with torch.no_grad():
                per_sample_loss = nn.CrossEntropyLoss(reduction='none')(
                    surrogate(adv_imgs_r), labels
                )
            update_mask = per_sample_loss > best_loss
            best_adv_imgs = torch.where(update_mask.view(-1, 1, 1, 1), adv_imgs_r, best_adv_imgs)
            best_loss = torch.where(update_mask, per_sample_loss, best_loss)

        adv_imgs = best_adv_imgs

        with torch.no_grad():
            report, stats, arrays = assert_within_eps(imgs, adv_imgs, target_eps, norm=norm)
            print("projection check:", report)

            # Clean accuracy
            clean_pred = surrogate(imgs).argmax(dim=1)
            clean_correct += (clean_pred == labels).sum().item()

            # Adversarial accuracy
            adv_pred = surrogate(adv_imgs).argmax(dim=1)
            adv_correct += (adv_pred == labels).sum().item()

            total += labels.numel()

        print(
            f"BATCH {i} | Clean acc: {clean_correct / max(total, 1):.4f} | "
            f"Adv acc against surrogate: {adv_correct / max(total, 1):.4f} ({adv_correct})"
        )
        if save_intermediate_results:
            res.append({"clean_img": imgs.cpu(), "adv_img": adv_imgs.cpu(), "label": labels.cpu()})
    final_clean_acc = clean_correct / max(total, 1)
    final_adv_acc = adv_correct / max(total, 1)
    print(f"Final Clean Acc: {final_clean_acc:.4f}, Final Adv Acc against surrogate: {final_adv_acc:.4f}")
    return {
        "surrogate_clean_acc": final_clean_acc,
        "surrogate_adv_acc": final_adv_acc,
    }


def run_image_gaussian_attack(ctx, **kwargs: Any) -> Dict[str, Any]:

    # if ctx.attack_type not in ("gaussian", "transfer"):
    #     raise ValueError(f"run_image_perturbation_attack only supports gaussian/transfer, got: {ctx.attack_type}")
    embedding_path = ctx.path_config.get_embedding_path(ctx.victim_model, ctx.dataset_name, ctx.inr_config, latent_dim=kwargs.get("latent_dim", 256))
    print(f"Using embedding path: {embedding_path}")

    # _, testloader = load_data(ctx.dataset_name, data_path=ctx.path_config.data_path)
    testloader = load_testloader(siren_path=ctx.inr_config.get_inr_path(ctx.path_config.base_path, ctx.dataset_name),
                                 siren_prefix=ctx.inr_config.prefix, 
                                 data_path=ctx.path_config.data_path, 
                                 dataset_name=ctx.dataset_name, 
                                 embedding_path=embedding_path)

    victim = load_victim_model(
        victim_model=ctx.victim_model, dataset_name=ctx.dataset_name, 
        device=ctx.device, testloader=testloader, return_wrapped=True, **kwargs,
    )

    sidelen = 32 if ctx.dataset_name == "cifar" else 28
    c_out = 3 if ctx.dataset_name == "cifar" else 1

    builder = BatchedINRBuilder(
        sidelen=sidelen,
        hidden_features=ctx.inr_config.width,
        hidden_layers=ctx.inr_config.depth,
        first_omega_0=ctx.inr_config.scale,
        hidden_omega_0=ctx.inr_config.scale,
        c_out=c_out,
    )

    # attack 
    def _l2_projection(images, adv_images, eps):
        delta = adv_images - images
        delta_norms = torch.norm(delta.view(delta.shape[0], -1), p=2, dim=1)
        factor = eps / delta_norms
        factor = torch.min(factor, torch.ones_like(delta_norms))
        delta = delta * factor.view(-1, 1, 1, 1)

        adv_images = torch.clamp(images + delta, min=-1.0, max=1.0).detach()
        return adv_images

    eps = kwargs.get("eps", DEFAULT_EPS[ctx.dataset_name] * 2) # because input image is scaled to [-1, 1]
    eps_l2 = get_target_eps(norm='l2', eps=eps, dataset_name=ctx.dataset_name)

    clean_correct, adv_correct, total = 0, 0, 0

    for i, batch in enumerate(testloader):
        params, init_params, img, embedding, label = batch if len(batch) == 5 else (batch[0], batch[1], batch[2], None, batch[3])
        img = img.to(ctx.device, non_blocking=True)
        label = label.to(ctx.device, non_blocking=True)

        #TODO: handle inr and embedding space attacks
        img_adv = img + torch.randn_like(img) * eps
        img_adv = _l2_projection(img, img_adv, eps_l2)
        
        report, _, _ = assert_within_eps(img, img_adv, eps_l2, norm='l2') # l2 only
        print(report)

        # evaluate clean vs adversarial on the victim model
        wts_and_bs, _ = builder.build_wts_and_bs_from_img(img, WeightSpaceFeatures(*init_params))
        wsfeat = WeightSpaceFeatures(*wts_and_bs).to(ctx.device)
        clean_pred = victim(wsfeat).argmax(dim=1)
        clean_correct += (clean_pred == label).sum().item()

        # build inr from perturbed image
        wts_and_bs_adv, _ = builder.build_wts_and_bs_from_img(img_adv, WeightSpaceFeatures(*init_params))
        wsfeat_adv = WeightSpaceFeatures(*wts_and_bs_adv).to(ctx.device)
        adv_pred = victim(wsfeat_adv).argmax(dim=1)
        adv_correct += (adv_pred == label).sum().item()

        total += label.numel()
        print(f"Batch {i}: Clean Acc {(clean_correct/total)*100:.2f}%, Adv Acc {(adv_correct/total)*100:.2f}%")

        if i % 10 == 0:
            builder.visualize_reconstruction(wts_and_bs=wsfeat, 
                                            wts_and_bs_adv=wsfeat_adv, 
                                            x=img, 
                                            x_adv=img_adv, 
                                            eps=eps_l2,
                                            steps=1,
                                            norm="l2",
                                            plot_dir=ctx.exp_plot_path, 
                                            title=f"attack_{i}")

    return {
        "clean_acc": clean_correct / max(total, 1),
        "adv_acc": adv_correct / max(total, 1),
    }


def run_image_transfer_attack(ctx, **kwargs: Any) -> Dict[str, Any]:
    from attacks.transfer.train_transfer_model.resnet import ResNet18

    embedding_path = ctx.path_config.get_embedding_path(ctx.victim_model, ctx.dataset_name, ctx.inr_config, latent_dim=kwargs.get("latent_dim", 256))
    print(f"Using embedding path: {embedding_path}")

    testloader = load_testloader(siren_path=ctx.inr_config.get_inr_path(ctx.path_config.base_path, ctx.dataset_name),
                                 siren_prefix=ctx.inr_config.prefix, 
                                 data_path=ctx.path_config.data_path, 
                                 dataset_name=ctx.dataset_name, 
                                 embedding_path=embedding_path)

    victim = kwargs['victim_wrapped']
    builder = kwargs["builder"]
    
    transfernet = ResNet18(in_c=3 if ctx.dataset_name == "cifar" else 1).to(ctx.device)
    tn_ckpt = torch.load(os.path.join(ctx.path_config.base_path, "assets", "attacks", "transfer", f"{ctx.dataset_name}.pth"), map_location="cpu", weights_only=False)["net"]
    tn_ckpt = {k.replace("module.", ""): v for k, v in tn_ckpt.items()}
    transfernet.load_state_dict(tn_ckpt)
    transfernet.eval()

    eps = kwargs.get("eps", DEFAULT_EPS[ctx.dataset_name] * 2)
    norm = kwargs.get("norm", "linf")
    steps = kwargs.get("steps", 20)

    target_eps = get_target_eps(norm=norm, eps=eps, dataset_name=ctx.dataset_name)


    attack = PGD_MAP[norm](model=transfernet, 
                eps=target_eps, 
                alpha=2 * target_eps / steps,
                steps=steps,
                img_scale=[-1, 1]
                )
    
    clean_correct, adv_correct, total = 0, 0, 0

    for i, batch in enumerate(testloader):
        params, init_params, img, embedding, label = batch if len(batch) == 5 else (batch[0], batch[1], batch[2], None, batch[3])
        img = img.to(ctx.device, non_blocking=True)
        label = label.to(ctx.device, non_blocking=True)

        #TODO: handle inr and embedding space attacks
        with torch.enable_grad():
            img_adv = attack(img, label)
            report, stats, arrays = assert_within_eps(img, img_adv, target_eps, norm=norm)
            print("projection check:", report)

        wts_and_bs, state_dicts = builder.build_wts_and_bs_from_img(img, WeightSpaceFeatures(*init_params))
        wsfeat = WeightSpaceFeatures(*wts_and_bs).to(ctx.device)
        clean_pred = victim(wsfeat).argmax(dim=1)
        clean_correct += (clean_pred == label).sum().item()

        # build inr from perturbed image 
        wts_and_bs_adv, state_dicts = builder.build_wts_and_bs_from_img(img_adv, WeightSpaceFeatures(*init_params))
        wsfeat = WeightSpaceFeatures(*wts_and_bs_adv).to(ctx.device)
        adv_pred = victim(wsfeat).argmax(dim=1)
        adv_correct += (adv_pred == label).sum().item()

        total += label.numel()
        print(f"Batch {i}: Clean Acc {(clean_correct/total)*100:.2f}%, Adv Acc {(adv_correct/total)*100:.2f}%")
        if i % 10 == 0:
            builder.visualize_reconstruction(WeightSpaceFeatures(*wts_and_bs), 
                                            WeightSpaceFeatures(*wts_and_bs_adv), 
                                            img, 
                                            img_adv, 
                                            eps=target_eps,
                                            steps=steps,
                                            norm=norm,
                                            plot_dir=ctx.exp_plot_path, 
                                            title=f"attack_{i}")

    return {
        "clean_acc": clean_correct / max(total, 1),
        "adv_acc": adv_correct / max(total, 1),
    }


#TODO
def run_inr_perturbation_attack(
    ctx,
    eps: float | None = None,
    logging: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Common pipeline for gaussian / transfer INR-space (weight-space) attacks.

    1. Build an INR+image DataLoader.
    2. Load victim model(s).
    3. For each batch: add perturbation to INR weights.
    4. Evaluate clean vs adversarial accuracy.

    Args:
        ctx: The :class:`Attacks` instance.
        eps: Perturbation strength (scales noise std for Gaussian, or L_inf bound
             for transfer).  Defaults to 0.3 for MNIST, 0.03 for CIFAR.
        logging: If True, save visualization plots.
        **kwargs: Additional parameters.

    Returns:
        Dict with ``clean_acc``, ``adv_acc``, ``total``, ``eps``, ``attack_space``.
    """
    if ctx.attack_type not in ("gaussian", "transfer"):
        raise ValueError(f"run_inr_perturbation_attack only supports gaussian/transfer, got: {ctx.attack_type}")

    # Default eps based on dataset
    if eps is None:
        eps = DEFAULT_EPS[ctx.dataset_name]

    # 1) Build loader over siren params + original images/labels
    inr_loader = ctx._build_original_and_inr_loader()

    # 2) Load victim model(s)
    # path_config is forwarded via **kwargs (added by Attacks.run())
    victim = load_victim_model(
        victim_model=ctx.victim_model,
        dataset_name=ctx.dataset_name,
        inr_config=ctx.inr_config,
        device=ctx.device,
        testloader=inr_loader,
        **kwargs,
    )

    # Setup logging if enabled
    if logging:
        sidelen = 32 if ctx.dataset_name == "cifar" else 28
        c_out = 3 if ctx.dataset_name == "cifar" else 1
        builder = BatchedINRBuilder(
            sidelen=sidelen,
            hidden_features=32,
            hidden_layers=1,
            c_out=c_out,
            steps=5000,
            lr=5e-4,
            amp=True,
            device=ctx.device,
        )
        plot_dir = os.path.join(ctx.exp_plot_path, "inr_perturb")
        os.makedirs(plot_dir, exist_ok=True)

    clean_correct = 0
    adv_correct = 0
    total = 0

    # 3) Process each batch
    for i, (params, img, y) in tqdm(enumerate(inr_loader), desc=f"INR {ctx.attack_type} attack"):
        wsfeat = WeightSpaceFeatures(*params).to(ctx.device)
        y = y.to(ctx.device, non_blocking=True)

        # Generate adversarial INR weights
        if ctx.attack_type == "gaussian":
            # Add Gaussian noise directly to weights and biases
            adv_weights = tuple(
                w + torch.randn_like(w) * eps for w in wsfeat.weights
            )
            adv_biases = tuple(
                b + torch.randn_like(b) * eps for b in wsfeat.biases
            )
            adv_wsfeat = WeightSpaceFeatures(adv_weights, adv_biases)

        elif ctx.attack_type == "transfer":
            # Transfer attack in INR space: random perturbation with L_inf clipping
            delta_weights = tuple(
                torch.clamp(torch.randn_like(w) * eps, -eps, eps) for w in wsfeat.weights
            )
            delta_biases = tuple(
                torch.clamp(torch.randn_like(b) * eps, -eps, eps) for b in wsfeat.biases
            )
            adv_weights = tuple(w + dw for w, dw in zip(wsfeat.weights, delta_weights))
            adv_biases = tuple(b + db for b, db in zip(wsfeat.biases, delta_biases))
            adv_wsfeat = WeightSpaceFeatures(adv_weights, adv_biases)

        # 4) Evaluate clean and adversarial predictions
        with torch.no_grad():
            if ctx.victim_model == "nfn":
                model = victim["nfnet"]
                clean_logits = model(wsfeat)
                adv_logits = model(adv_wsfeat)

            elif ctx.victim_model == "nft":
                nfnet: AutoEncoder = victim["nfnet"]
                clf: nn.Module = victim["clf"]
                # INR -> embedding -> logits
                clean_emb = nfnet.encode(wsfeat)
                adv_emb = nfnet.encode(adv_wsfeat)
                clean_logits = clf(clean_emb.view(clean_emb.shape[0], 16, 256))
                adv_logits = clf(adv_emb.view(adv_emb.shape[0], 16, 256))

            elif ctx.victim_model == "dws":
                dws_model = victim["dws"]
                # Convert WeightSpaceFeatures to DWS format (transpose + feature dim)
                clean_weights_dws, clean_biases_dws = wsfeat_to_dws(wsfeat)
                clean_logits = dws_model((clean_weights_dws, clean_biases_dws))

                adv_weights_dws, adv_biases_dws = wsfeat_to_dws(adv_wsfeat)
                adv_logits = dws_model((adv_weights_dws, adv_biases_dws))

            elif ctx.victim_model == "scalegmn":
                # ScaleGMN requires graph conversion
                scalegmn_config = victim.get("config", {})
                batch_params = get_scalegmn_batch_params(scalegmn_config)

                clean_batch = wsfeat_to_pyg_batch(wsfeat, **batch_params)
                adv_batch = wsfeat_to_pyg_batch(adv_wsfeat, **batch_params)

                clean_batch = clean_batch.to(ctx.device)
                adv_batch = adv_batch.to(ctx.device)

                clean_logits = victim["scalegmn"](clean_batch)
                adv_logits = victim["scalegmn"](adv_batch)

            else:
                raise ValueError(f"Unsupported victim_model: {ctx.victim_model}")

            clean_pred = clean_logits.argmax(dim=1)
            adv_pred = adv_logits.argmax(dim=1)

            clean_correct += (clean_pred == y).sum().item()
            adv_correct += (adv_pred == y).sum().item()
            total += y.numel()

        # Visualization for debugging
        if logging and i % 10 == 0:
            adv_img = builder.build_img_from_wts_and_bs(
                wts_and_bs=adv_wsfeat.to("cpu"), if_wsfeat=True
            ).detach().cpu()
            img_clean = (img.permute(0, 2, 3, 1).detach().cpu() + 1.0) / 2.0

            fig, axes = plt.subplots(2, 2, figsize=(10, 10))
            for j in range(min(2, img_clean.shape[0])):
                axes[j, 0].imshow(img_clean[j])
                axes[j, 0].set_title("Clean image")
                axes[j, 1].imshow(adv_img[j])
                axes[j, 1].set_title(f"Recon from {ctx.attack_type} perturbed INR")
                axes[j, 0].axis("off")
                axes[j, 1].axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, f"batch_{i}.png"))
            plt.close(fig)

    return {
        "clean_acc": clean_correct / max(total, 1),
        "adv_acc": adv_correct / max(total, 1),
        "total": total,
        "eps": eps,
        "attack_space": "inr",
        "attack_type": ctx.attack_type,
    }

#TODO
def run_inr_pgd_attack(
    ctx,
    eps: float | None = None,
    steps: int | None = None,
    gamma: Optional[float] = None,
    logging: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """PGD directly in INR (weight-space) using siren parameters as inputs.

    Supports ``victim_model`` in ``('nfn', 'nft', 'dws', 'scalegmn', 'inr2vec')``.

    Args:
        ctx: The :class:`Attacks` instance.
        eps: L-inf perturbation budget (``None`` = dataset default).
        steps: Number of PGD steps (``None`` = 20).
        gamma: Step size (``None`` = ``2*eps/steps``).
        logging: Save visualisation plots.
        **kwargs: Forwarded to model loading helpers.
    """
    if logging:
        builder = BatchedINRBuilder(
            sidelen=32 if ctx.dataset_name == "cifar" else 28,
            hidden_features=32,
            hidden_layers=1,
            c_out=3 if ctx.dataset_name == "cifar" else 1,
            steps=5000,
            lr=5e-4,
            amp=True,
            device=ctx.device,
        )

    if ctx.victim_model not in ("nfn", "nft", "dws", "scalegmn", "inr2vec"):
        raise ValueError(
            f"INR-space PGD currently supports victim_model in ['nfn', 'nft', 'dws', 'scalegmn', 'inr2vec'], got {ctx.victim_model}."
        )

    # Build loader over siren params + original images/labels
    inr_loader = ctx._build_original_and_inr_loader(batch_size=kwargs.get("batch_size", 256))

    # Load victim model(s) using INR-based batch
    victim = load_victim_model(
        ctx.victim_model, ctx.dataset_name,
        ctx.path_config, ctx.inr_config,
        at_type=ctx._get_at_type() if hasattr(ctx, '_get_at_type') else None,
        **kwargs,
    )

    if eps is None:
        eps = DEFAULT_EPS[ctx.dataset_name]
    if steps is None:
        steps = 20

    eps = eps * 2  # siren params are trained with images in [-1, 1] range
    if gamma is None:
        print(eps, steps)
        gamma = 2.0 * eps / max(steps, 1)

    if ctx.victim_model == "nfn":
        model = victim["nfnet"]  # inr -> logit

    elif ctx.victim_model == "nft":
        nfnet: AutoEncoder = victim["nfnet"]  # inr -> embedding
        clf: nn.Module = victim["clf"]  # embedding -> logit
        model = NFTINRWrapper(nfnet, clf)

    elif ctx.victim_model == "dws":
        model = DWSINRWrapper(victim["dws"])

    elif ctx.victim_model == "scalegmn":
        # ScaleGMN wrapper to convert WeightSpaceFeatures to graph format
        scalegmn_config = victim.get("config", {})
        scalegmn_args = scalegmn_config.get("scalegmn_args", {})
        scalegmn_direction = scalegmn_args.get("direction", "forward")
        scalegmn_node_pos_embed = scalegmn_args.get("node_pos_embed", False)
        scalegmn_edge_pos_embed = scalegmn_args.get("edge_pos_embed", False)
        model = ScaleGMNINRWrapper(
            scalegmn_model=victim["scalegmn"],
            direction=scalegmn_direction,
            node_pos_embed=scalegmn_node_pos_embed,
            edge_pos_embed=scalegmn_edge_pos_embed,
        )

    elif ctx.victim_model == "inr2vec":
        encoder = victim["encoder"]  # INR matrix -> embedding
        clf = victim["clf"]  # embedding -> logit
        hidden_dim = victim.get("hidden_dim", 32)
        model = INR2VecWrapper(encoder, clf, hidden_dim)

    else:
        raise ValueError(f"Unsupported victim_model: {ctx.victim_model}")

    clean_correct = 0
    adv_correct = 0
    total = 0
    proj_mode = kwargs.get("proj_mode", "icop")

    batched_renderer, initial_params = get_batch_siren(ctx.dataset_name)  # dset_type matching
    attack = PGDWSFeat(model=model,
                       eps=eps,
                       steps=steps,
                       proj_mode=proj_mode,
                       renderer=batched_renderer,
                       eps_img=eps,
                       )

    for i, (params, img, _, y) in tqdm(enumerate(inr_loader)):
        wsfeat = WeightSpaceFeatures(*params).to(ctx.device)
        y = y.to(ctx.device, non_blocking=True)

        adv_wsfeat = attack(wsfeat, y)
        with torch.no_grad():
            clean_logits = model(wsfeat)
            adv_logits = model(adv_wsfeat)

            clean_pred = clean_logits.argmax(dim=1)
            adv_pred = adv_logits.argmax(dim=1)

            clean_correct += (clean_pred == y).sum().item()
            adv_correct += (adv_pred == y).sum().item()
            total += y.numel()

        if logging and i % 10 == 0:
            # transform adv_wsfeat back to image space and save it side by side with clean_img
            adv_img = builder.build_img_from_wts_and_bs(wts_and_bs=adv_wsfeat.to("cpu"), if_wsfeat=True).detach().cpu()
            img = img.permute(0, 2, 3, 1).detach().cpu()
            img = (img + 1.0) / 2.0

            fig, axes = plt.subplots(2, 2, figsize=(10, 10))
            for j in range(2):
                axes[j, 0].imshow(img[j])
                axes[j, 0].set_title("Clean image")
                axes[j, 1].imshow(adv_img[j])
                axes[j, 1].set_title("Reconstructed from Perturbed INR")
                axes[j, 0].axis("off"), axes[j, 1].axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(ctx.exp_plot_path, f"{i}.png"))
            plt.close(fig)

    return {
        "clean_acc": clean_correct / max(total, 1),
        "adv_acc": adv_correct / max(total, 1),
        "total": total,
        "eps": eps,
        "steps": steps,
        "gamma": gamma,
        "attack_space": "inr",
    }

#TODO
def run_embedding_pgd_attack(
    ctx,
    eps_std: Optional[float] = None,
    steps: int = 10,
    alpha_std: Optional[float] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """PGD attack directly on embeddings using std-normalized epsilon bounds.

    Supports ``victim_model`` in ``('nft', 'inr2vec')``.

    Args:
        ctx: The :class:`Attacks` instance.
        eps_std: Perturbation bound in std units. If None, uses DEFAULT_EPS_STD for dataset.
        steps: Number of PGD steps (default: 10).
        alpha_std: Step size in std units. If None, uses eps_std / 4.
        **kwargs: Additional arguments passed to victim model loading.

    Returns:
        Dict with clean_acc, adv_acc, attack parameters, and embedding statistics.
    """
    if ctx.victim_model not in ("nft", "inr2vec"):
        raise ValueError(
            f"Embedding-space PGD supports victim_model='nft' or 'inr2vec' only, got {ctx.victim_model}"
        )

    # Use dataset-specific default eps_std if not provided
    if eps_std is None:
        eps_std = DEFAULT_EPS_STD.get(ctx.dataset_name, 0.1)
        print(f"Using default eps_std={eps_std} for dataset '{ctx.dataset_name}'")

    # Build loader over siren params, original images, embeddings and labels
    siren_path = ctx.get_siren_path()
    siren_prefix = ctx.inr_config.prefix

    # Get embedding path based on victim model
    if ctx.victim_model == "nft":
        latent_dim = kwargs.get("latent_dim", 256)
        embedding_path = os.path.join(
            ctx.path_config.get_basemodel_dir(
                model="nft", dataset=ctx.dataset_name,
                inr_config=ctx.inr_config, latent_dim=latent_dim,
            ),
            "inr2array",
            "embeddings.pt",
        )
    elif ctx.victim_model == "inr2vec":
        embedding_path = ctx.path_config.get_embedding_path(
            "inr2vec", ctx.dataset_name, ctx.inr_config
        )
    else:
        raise ValueError(f"Unsupported victim_model: {ctx.victim_model}")

    print(f"Loading embeddings from: {embedding_path}")

    dset = SirenOriginalAndEmbeddingDataset(
        siren_path=siren_path,
        siren_prefix=siren_prefix,
        data_path=os.path.join(ctx.base_path, "raw"),
        embedding_path=embedding_path,
        split="test",
        split_points=[45000, 50000] if ctx.dataset_name == "cifar" else [55000, 60000],
    )
    emb_loader = DataLoader(dset, batch_size=64, shuffle=False, num_workers=8, drop_last=False)

    # Load victim model (nfnet/encoder + classifier)
    # path_config is forwarded via **kwargs (added by Attacks.run())
    victim = load_victim_model(
        victim_model=ctx.victim_model,
        dataset_name=ctx.dataset_name,
        inr_config=ctx.inr_config,
        device=ctx.device,
        testloader=emb_loader,
        **kwargs,
    )
    clf: nn.Module = victim["clf"]

    # Create wrapper that handles different embedding shapes
    if ctx.victim_model == "nft":
        # NFT: embeddings are (B, 16, 256) - TransformerClassifier expects this shape
        class NFTEmbeddingWrapper(nn.Module):
            def __init__(self, clf: nn.Module):
                super().__init__()
                self.clf = clf

            def forward(self, embedding: torch.Tensor) -> torch.Tensor:
                # Embeddings should be (B, 16, 256)
                if embedding.dim() == 2:
                    # If flattened, reshape to (B, 16, 256)
                    embedding = embedding.view(embedding.shape[0], 16, -1)
                return self.clf(embedding)

        model = NFTEmbeddingWrapper(clf).to(ctx.device)

    elif ctx.victim_model == "inr2vec":
        # INR2Vec: embeddings are (B, embedding_dim) - FcClassifier expects this shape
        class INR2VecEmbeddingWrapper(nn.Module):
            def __init__(self, clf: nn.Module):
                super().__init__()
                self.clf = clf

            def forward(self, embedding: torch.Tensor) -> torch.Tensor:
                # Embeddings should be (B, embedding_dim)
                if embedding.dim() == 3:
                    # If (B, N, D), flatten to (B, N*D)
                    embedding = embedding.view(embedding.shape[0], -1)
                return self.clf(embedding)

        model = INR2VecEmbeddingWrapper(clf).to(ctx.device)

    model.eval()

    # Pre-compute embedding statistics from the dataset
    class EmbeddingOnlyDataset(torch.utils.data.Dataset):
        def __init__(self, base_dset):
            self.base_dset = base_dset

        def __len__(self):
            return len(self.base_dset)

        def __getitem__(self, idx):
            # SirenOriginalAndEmbeddingDataset returns: (params, img, encoder_B, embedding, label)
            batch = self.base_dset[idx]
            embedding = batch[3]  # embedding is at index 3
            label = batch[4]      # label is at index 4
            return embedding, label

    emb_only_dset = EmbeddingOnlyDataset(dset)
    stats_loader = DataLoader(emb_only_dset, batch_size=256, shuffle=False, num_workers=8)

    print("Computing embedding statistics...")
    emb_stats = compute_embedding_stats(stats_loader, encoder=None, device=ctx.device)
    print(f"Embedding stats - mean: {emb_stats['mean']:.4f}, std: {emb_stats['std']:.4f}, "
          f"min: {emb_stats['min']:.4f}, max: {emb_stats['max']:.4f}")

    # Create PGDEmbedding attack with pre-computed std
    attack = PGDEmbedding(
        model=model,
        eps_std=eps_std,
        alpha_std=alpha_std,
        steps=steps,
        emb_std=emb_stats['std'],
        random_start=True,
    )

    clean_correct = 0
    adv_correct = 0
    total = 0

    print(f"Running embedding PGD attack with eps_std={eps_std}, steps={steps}")

    for batch in tqdm(emb_loader, desc="Embedding PGD"):
        # SirenOriginalAndEmbeddingDataset returns: (params, img, encoder_B, embedding, label)
        params, img, encoder_B, embedding, y = batch

        embedding = embedding.to(ctx.device, non_blocking=True)
        y = y.to(ctx.device, non_blocking=True)

        # Run PGDEmbedding attack
        adv_embedding = attack(embedding, y)

        with torch.no_grad():
            clean_logits = model(embedding)
            adv_logits = model(adv_embedding)

            clean_pred = clean_logits.argmax(dim=1)
            adv_pred = adv_logits.argmax(dim=1)

            clean_correct += (clean_pred == y).sum().item()
            adv_correct += (adv_pred == y).sum().item()
            total += y.numel()

    clean_acc = clean_correct / max(total, 1)
    adv_acc = adv_correct / max(total, 1)

    print(f"Results - Clean Acc: {clean_acc:.4f}, Adv Acc: {adv_acc:.4f}")

    return {
        "clean_acc": clean_acc,
        "adv_acc": adv_acc,
        "total": total,
        "eps_std": eps_std,
        "alpha_std": alpha_std if alpha_std is not None else eps_std / 4,
        "steps": steps,
        "emb_std": emb_stats['std'].item() if hasattr(emb_stats['std'], 'item') else emb_stats['std'],
        "emb_mean": emb_stats['mean'].item() if hasattr(emb_stats['mean'], 'item') else emb_stats['mean'],
        "attack_space": "embedding",
        "victim_model": ctx.victim_model,
    }
