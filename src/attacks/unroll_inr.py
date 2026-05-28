import time
import torch 
from tqdm import tqdm
import torch.nn as nn
from torch.func import vmap

from inr.siren_utils import get_mgrid
from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures, params_to_state_dicts

def run_unroll_time_measurement(
        dataset_name,
        device='cuda',
        **kwargs):
    """
    Unrolled PGD attack: exact gradient through INR fitting.
    Same interface as run_pgd.
    """
 
    # Load victim & loader
    victim = kwargs["victim_wrapped"]
    victim.eval()
    _, _, testloader = kwargs['dataloader']
    builder = kwargs['builder']
 
    # PGD config
    eps = kwargs.get("eps", 0.3)
    alpha = kwargs.get("alpha", 0.01)
    pgd_steps = kwargs.get("pgd_steps", 20)
    img_scale = kwargs.get("img_scale", [-1, 1])
 
    # Fitting config
    fitting_steps = kwargs.get("fitting_steps", 5000)
    fitting_lr = kwargs.get("fitting_lr", 5e-4)
    unroll_batch_size = kwargs.get("unroll_batch_size", None)
 
    # Measure only mode (no PGD, just time 1 forward+backward)
    measure_only = kwargs.get("measure_only", False)
 
    # SIREN setup
    H, W, C = builder.sidelen, builder.sidelen, builder.c_out
    model_template = builder._create_model_template()
    buffers = dict(model_template.named_buffers())
    coords = get_mgrid(builder.sidelen, 2).to(device)
    model_keys = list(dict(model_template.named_parameters()).items())
    model_keys = [k for k, _ in model_keys]
 
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
 
    # Batched forward via vmap
    batched_forward = vmap(builder._single_forward, in_dims=(None, 0, None, None))
 
    if measure_only:
        print(f"Running unrolled measurement: fitting_steps={fitting_steps}, lr={fitting_lr}")
    else:
        print(f"Running unrolled PGD: eps={eps}, alpha={alpha}, pgd_steps={pgd_steps}, "
              f"fitting_steps={fitting_steps}, lr={fitting_lr}")
 
    clean_correct, adv_correct, total = 0, 0, 0
    timing_results = []
 
    for batch_idx, batch in tqdm(enumerate(testloader)):
        inrs, init_params_batch, imgs, labels = batch
 
        labels = labels.to(device, non_blocking=True)
        srcs = imgs.to(device, non_blocking=True)
 
        B = srcs.shape[0]
        if unroll_batch_size is not None:
            B = min(B, unroll_batch_size)
            srcs = srcs[:B]
            labels = labels[:B]
            # Trim init_params_batch too
            init_params_batch = tuple(
                tuple(t[:B] for t in level) if isinstance(level, (list, tuple)) else level[:B]
                for level in init_params_batch
            )
 
        # Get init params as list of state dicts
        init_wsfeat = WeightSpaceFeatures(*init_params_batch).to(device)
        init_state_dicts = params_to_state_dicts(model_keys, init_wsfeat)
 
        # Stack init params for batched ops
        def get_batched_init():
            bp = {}
            for k in model_keys:
                bp[k] = torch.stack(
                    [init_state_dicts[j][k] for j in range(B)]
                ).to(device).detach()
            return bp
 
        # Initialize adversarial images
        adv_imgs = srcs.clone().detach()
 
        if not measure_only:
            # Random start
            adv_imgs = adv_imgs + torch.empty_like(adv_imgs).uniform_(-eps, eps)
            adv_imgs = torch.clamp(adv_imgs, min=img_scale[0], max=img_scale[1])
 
        n_pgd = 1 if measure_only else pgd_steps
 
        torch.cuda.synchronize()
        batch_start = time.time()
 
        for pgd_step in range(n_pgd):
            # Target images with grad tracking
            targets = adv_imgs.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
            targets = targets.detach().requires_grad_(True)
 
            # Fresh init params for fitting (each PGD step refits from scratch)
            batched_params = {k: v.clone().requires_grad_(True)
                             for k, v in get_batched_init().items()}
 
            # Adam state (in-graph)
            m = {k: torch.zeros_like(v) for k, v in batched_params.items()}
            v = {k: torch.zeros_like(v) for k, v in batched_params.items()}
 
            # === Unrolled fitting ===
            for t in range(1, fitting_steps + 1):
                preds = batched_forward(model_template, batched_params, buffers, coords)
                preds = preds.reshape(B, H, W, C)
 
                per_sample_loss = ((preds - targets) ** 2).mean(dim=(1, 2, 3))
                total_loss = per_sample_loss.sum()
 
                grads = torch.autograd.grad(
                    total_loss, list(batched_params.values()), create_graph=True
                )
 
                new_params = {}
                for (k, p), g in zip(batched_params.items(), grads):
                    m[k] = beta1 * m[k] + (1 - beta1) * g
                    v[k] = beta2 * v[k] + (1 - beta2) * (g ** 2)
                    m_hat = m[k] / (1 - beta1 ** t)
                    v_hat = v[k] / (1 - beta2 ** t)
                    new_params[k] = p - fitting_lr * m_hat / (v_hat.sqrt() + eps_adam)
                batched_params = new_params
 
            # === Forward through classifier ===
            # Build WeightSpaceFeatures from batched params (preserving graph)
            weights_list, biases_list = [], []
            for k in sorted(batched_params.keys()):
                if 'weight' in k:
                    weights_list.append(batched_params[k])
                elif 'bias' in k:
                    biases_list.append(batched_params[k])
 
            weights_nfn = [w.unsqueeze(1) if w.dim() == 3 else w for w in weights_list]
            biases_nfn = [b.unsqueeze(1) if b.dim() == 2 else b for b in biases_list]
            wsfeat = WeightSpaceFeatures(tuple(weights_nfn), tuple(biases_nfn)).to(device)
 
            logits = victim(wsfeat)
            cls_loss = nn.CrossEntropyLoss()(logits, labels)
 
            # === Backward to image ===
            image_grad = torch.autograd.grad(cls_loss, targets, retain_graph=False)[0]
            # image_grad: (B, H, W, C) → convert back to (B, C, H, W)
            image_grad = image_grad.permute(0, 3, 1, 2)
 
            if not measure_only:
                # PGD update
                adv_imgs = adv_imgs.detach() + alpha * image_grad.sign()
                delta = torch.clamp(adv_imgs - srcs, min=-eps, max=eps)
                adv_imgs = torch.clamp(srcs + delta, min=img_scale[0], max=img_scale[1]).detach()
 
            if measure_only or (pgd_step % 5 == 0):
                print(f"  [PGD step {pgd_step+1}/{n_pgd}] cls_loss: {cls_loss.item():.4f} "
                      f"grad_norm: {image_grad.reshape(B, -1).norm(dim=1).mean().item():.4f}")
 
        torch.cuda.synchronize()
        batch_time = time.time() - batch_start
 
        # === Evaluate ===
        with torch.no_grad():
            # Refit clean images through normal pipeline
            clean_wsfeat, _ = builder.build_wts_and_bs_from_img(
                srcs, WeightSpaceFeatures(*init_params_batch)
            )
            clean_wsfeat = WeightSpaceFeatures(*clean_wsfeat).to(device)
            clean_pred = victim(clean_wsfeat).argmax(dim=1)
            clean_correct += (clean_pred == labels).sum().item()
 
            # Refit adversarial images through normal pipeline
            adv_wsfeat, _ = builder.build_wts_and_bs_from_img(
                adv_imgs, WeightSpaceFeatures(*init_params_batch)
            )
            adv_wsfeat = WeightSpaceFeatures(*adv_wsfeat).to(device)
            adv_pred = victim(adv_wsfeat).argmax(dim=1)
            adv_correct += (adv_pred == labels).sum().item()
 
            total += labels.numel()
 
        timing_results.append({
            "batch_size": B,
            "total_time": batch_time,
            "per_sample_time": batch_time / B,
        })
 
        print(
            f"BATCH {batch_idx} ({B} samples, {batch_time:.1f}s, {batch_time/B:.1f}s/sample) | "
            f"Clean acc: {clean_correct / max(total, 1):.4f} | "
            f"Adv acc: {adv_correct / max(total, 1):.4f} ({adv_correct})"
        )
 
        if measure_only:
            break  # Only 1 batch for measurement
 
    # === Summary ===
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
 
    final_clean_acc = clean_correct / max(total, 1)
    final_adv_acc = adv_correct / max(total, 1)
 
    if timing_results:
        total_samples = sum(r['batch_size'] for r in timing_results)
        total_time_all = sum(r['total_time'] for r in timing_results)
        avg_per_sample = total_time_all / total_samples
 
        print(f"Clean acc: {final_clean_acc:.4f}")
        print(f"Adv acc: {final_adv_acc:.4f}")
        print(f"Avg per-sample time ({n_pgd} PGD steps): {avg_per_sample:.1f}s")
 
        if measure_only:
            print(f"\n--- Projected costs ---")
            print(f"1 PGD step x 10,000 samples:   {avg_per_sample * 10000 / 3600:.1f} hours")
            print(f"20 PGD steps x 10,000 samples:  {avg_per_sample * 20 * 10000 / 3600:.1f} hours "
                  f"({avg_per_sample * 20 * 10000 / 3600 / 24:.1f} days)")
 
    return {
        "clean_acc": final_clean_acc,
        "adv_acc": final_adv_acc,
        "total": total,
        "timing": timing_results,
        "avg_per_sample_time": avg_per_sample if timing_results else None,
    }
