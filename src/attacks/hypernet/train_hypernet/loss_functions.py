import torch
import torch.nn.functional as F
import torch.autograd.forward_ad as fwAD

from .diff_operators import *
from .modules  import *


def image_mse(mask, model_output, gt):
    if mask is None:
        return {'img_loss': ((model_output['model_out'] - gt['img']) ** 2).mean()}
    else:
        return {'img_loss': (mask * (model_output['model_out'] - gt['img']) ** 2).mean()}


def image_l1(mask, model_output, gt):
    if mask is None:
        return {'img_loss': torch.abs(model_output['model_out'] - gt['img']).mean()}
    else:
        return {'img_loss': (mask * torch.abs(model_output['model_out'] - gt['img'])).mean()}


def image_mse_TV_prior(mask, k1, model, model_output, gt):
    coords_rand = 2 * (torch.rand((model_output['model_in'].shape[0],
                                   model_output['model_in'].shape[1] // 2,
                                   model_output['model_in'].shape[2])).cuda() - 0.5)
    rand_input = {'coords': coords_rand}
    rand_output = model(rand_input)

    if mask is None:
        return {'img_loss': ((model_output['model_out'] - gt['img']) ** 2).mean(),
                'prior_loss': k1 * (torch.abs(gradient(
                    rand_output['model_out'], rand_output['model_in']))).mean()}
    else:
        return {'img_loss': (mask * (model_output['model_out'] - gt['img']) ** 2).mean(),
                'prior_loss': k1 * (torch.abs(gradient(
                    rand_output['model_out'], rand_output['model_in']))).mean()}


def image_mse_FH_prior(mask, k1, model, model_output, gt):
    coords_rand = 2 * (torch.rand((model_output['model_in'].shape[0],
                                   model_output['model_in'].shape[1] // 2,
                                   model_output['model_in'].shape[2])).cuda() - 0.5)
    rand_input = {'coords': coords_rand}
    rand_output = model(rand_input)

    img_hessian, status = hessian(rand_output['model_out'],
                                                 rand_output['model_in'])
    img_hessian = img_hessian.view(*img_hessian.shape[0:2], -1)
    hessian_norm = img_hessian.norm(dim=-1, keepdim=True)

    if mask is None:
        return {'img_loss': ((model_output['model_out'] - gt['img']) ** 2).mean(),
                'prior_loss': k1 * (torch.abs(hessian_norm)).mean()}
    else:
        return {'img_loss': (mask * (model_output['model_out'] - gt['img']) ** 2).mean(),
                'prior_loss': k1 * (torch.abs(hessian_norm)).mean()}


def latent_loss(model_output):
    return torch.mean(model_output['latent_vec'] ** 2)


def hypo_weight_loss(model_output):
    weight_sum = 0
    total_weights = 0

    for weight in model_output['hypo_params'].values():
        weight_sum += torch.sum(weight ** 2)
        total_weights += weight.numel()

    return weight_sum * (1 / total_weights)


def image_hypernetwork_loss(mask, kl, fw, model_output, gt):
    return {'img_loss': image_mse(mask, model_output, gt)['img_loss'],
            'latent_loss': kl * latent_loss(model_output),
            'hypo_weight_loss': fw * hypo_weight_loss(model_output)}


def classification_loss(model_output, gt, victim, convert_fn):
    """
    Compute classification loss through victim model.

    Args:
        model_output: Contains 'hypo_params' from hypernet
        gt: Contains 'label' for classification target
        victim: VictimWrapper that classifies INR weights
        convert_fn: Function to convert hypo_params to WeightSpaceFeatures

    Returns:
        Cross-entropy loss
    """
    hypo_params = model_output['hypo_params']
    labels = gt['label']

    # Convert hypo_params to WeightSpaceFeatures
    wsfeat = convert_fn(hypo_params)

    # Get predictions from victim
    logits = victim(wsfeat)

    # Compute cross-entropy loss
    ce_loss = F.cross_entropy(logits, labels)
    acc = torch.tensor((logits.argmax(dim=1) == labels).float().mean())

    return ce_loss, acc


class CurriculumClsWeight:
    """Curriculum learning for cls_weight: ramps up from 0 to target over warmup_steps."""
    def __init__(self, target_weight, warmup_steps, delay_steps=0):
        self.target_weight = target_weight
        self.warmup_steps = warmup_steps
        self.delay_steps = delay_steps  # Steps before cls_loss kicks in
        self.current_step = 0

    def get_weight(self):
        if self.current_step < self.delay_steps:
            return 0.0
        adjusted_step = self.current_step - self.delay_steps
        progress = min(adjusted_step / max(self.warmup_steps, 1), 1.0)
        return self.target_weight * progress

    def step(self):
        self.current_step += 1


class CurriculumLossWeights:
    """
    Curriculum learning that scales up reconstruction losses when cls_loss is introduced.

    After delay_steps, other loss weights (img, kl, fw) are scaled up by recon_scale_factor
    to counterbalance the newly introduced cls_loss.
    """
    def __init__(self, cls_weight, delay_steps, recon_scale_factor=2.5, warmup_steps=1, lr_decay_factor=0.1):
        self.cls_weight = cls_weight
        self.delay_steps = delay_steps
        self.recon_scale_factor = recon_scale_factor  # Scale factor for img/kl/fw after cls starts
        self.warmup_steps = warmup_steps  # Steps to ramp up cls_weight
        self.lr_decay_factor = lr_decay_factor  # LR multiplier after delay (e.g., 0.1 = 10x smaller)
        self.current_step = 0
        self._lr_decayed = False  # Track if LR decay has been applied

    def get_cls_weight(self):
        if self.current_step < self.delay_steps:
            return 0.0
        adjusted_step = self.current_step - self.delay_steps
        progress = min(adjusted_step / max(self.warmup_steps, 1), 1.0)
        return self.cls_weight * progress

    def get_recon_scale(self):
        """Returns scale factor for reconstruction losses (img, kl, fw)."""
        if self.current_step < self.delay_steps:
            return 1.0
        # Ramp up scale factor along with cls_weight
        adjusted_step = self.current_step - self.delay_steps
        progress = min(adjusted_step / max(self.warmup_steps, 1), 1.0)
        return 1.0 + (self.recon_scale_factor - 1.0) * progress

    def should_decay_lr(self):
        """Returns True once when it's time to decay LR (at delay_steps)."""
        if not self._lr_decayed and self.current_step >= self.delay_steps:
            self._lr_decayed = True
            return True
        return False

    def step(self):
        self.current_step += 1


def perturb_inr_params(hypo_params, alpha=0.001):
    """Perturb INR parameters with uniform noise in [-alpha, alpha]."""
    perturbed = {}
    for key, weight in hypo_params.items():
        noise = 2 * alpha * torch.rand_like(weight) - alpha
        perturbed[key] = weight + noise
    return perturbed


def derivative_loss_fd(model, model_input, gt, hypo_params, alpha=0.001, builder=None, convert_fn=None):
    """
    Compute finite difference derivative loss for hypernet.

    Measures how well the hypernet's Jacobian (d_output/d_input) matches
    the true image→INR derivative using finite differences.

    Args:
        model: Hypernet model
        model_input: Input to hypernet (contains 'img_sparse')
        gt: Ground truth (contains 'img' as flattened (B, H*W, C))
        hypo_params: Predicted INR parameters from hypernet
        alpha: Perturbation magnitude for finite differences
        builder: BatchedINRBuilder for rendering INR to image
        convert_fn: Function to convert hypo_params to WeightSpaceFeatures

    Returns:
        FD derivative loss (scalar tensor)
    """
    # Get input image (sparse image fed to hypernet)
    img_sparse = model_input['img_sparse']  # (B, C, H, W)
    device = img_sparse.device
    batch_size = img_sparse.shape[0]

    # Perturb INR parameters
    perturbed_params = perturb_inr_params(hypo_params, alpha=alpha)

    with torch.no_grad():
        # Render perturbed INR to image
        if builder is not None and convert_fn is not None:
            # Convert to WeightSpaceFeatures and render using builder
            perturbed_wsfeat = convert_fn(perturbed_params)
            # Render to get image: (B, H, W, C)
            x_p = builder.build_img_from_wts_and_bs(perturbed_wsfeat, if_wsfeat=True)
            # Flatten to (B, H*W*C)
            flat_x_p = x_p.reshape(batch_size, -1)
        else:
            # No builder available, return zero loss
            return torch.tensor(0.0, device=device)

    # Get original image from gt (already flattened: (B, H*W, C))
    flat_x = gt['img'].reshape(batch_size, -1)  # (B, H*W*C)

    # Finite difference target: (x_p - x) / alpha
    delta_x = ((flat_x_p - flat_x) / alpha).detach()  # (B, H*W*C)

    # Flatten INR parameters for derivative computation
    flat_target_params = torch.cat([p.reshape(batch_size, -1) for p in hypo_params.values()], dim=1)
    flat_perturbed_params = torch.cat([p.reshape(batch_size, -1) for p in perturbed_params.values()], dim=1)

    # Finite difference in parameter space
    delta_params = ((flat_perturbed_params - flat_target_params) / alpha).detach()

    # Forward-mode AD to compute Jacobian-vector product
    # Input: img_sparse, tangent: delta_x (reshaped to match img_sparse)
    # Output: INR params, tangent: should match delta_params
    with fwAD.dual_level():
        # Flatten img_sparse: (B, C, H, W) -> (B, C*H*W)
        flat_input = img_sparse.reshape(batch_size, -1)
        dual_input = fwAD.make_dual(flat_input, delta_x)

        # Reshape back to (B, C, H, W) for model input
        C, H, W = img_sparse.shape[1:]
        dual_img_sparse = dual_input.view(batch_size, C, H, W)

        # Run forward pass with dual numbers
        dual_model_input = {'img_sparse': dual_img_sparse}
        # Copy other inputs
        for k, v in model_input.items():
            if k != 'img_sparse':
                dual_model_input[k] = v

        dual_output = model(dual_model_input)

        # Extract tangent from output parameters
        tangents = []
        for key in hypo_params.keys():
            if key in dual_output['hypo_params']:
                _, tangent = fwAD.unpack_dual(dual_output['hypo_params'][key])
                tangents.append(tangent.reshape(batch_size, -1))

        if len(tangents) == 0:
            # Dual numbers not propagated, return zero loss
            return torch.tensor(0.0, device=device)

        d_hat = torch.cat(tangents, dim=1)  # (B, total_params)

    # Compute MSE between predicted and target derivatives
    loss_der = (d_hat - delta_params).pow(2).mean()

    return loss_der


def image_hypernetwork_loss_with_cls(mask, kl, fw, cls_weight, model_output, gt, victim=None, convert_fn=None,
                                      enable_fd=False, lam_der=0.0, alpha=0.001, model=None, model_input=None, builder=None):
    """
    Hypernetwork loss with classification loss through victim model and optional FD loss.

    Args:
        mask: Optional mask for image loss
        kl: Weight for latent loss
        fw: Weight for hypo weight loss
        cls_weight: Weight for classification loss (can be float, CurriculumClsWeight, or CurriculumLossWeights)
        model_output: Model output containing 'model_out', 'latent_vec', 'hypo_params'
        gt: Ground truth containing 'img' and 'label'
        victim: VictimWrapper for classification (optional, required if cls_weight > 0)
        convert_fn: Function to convert hypo_params to WeightSpaceFeatures
        enable_fd: Enable finite difference derivative loss (default: False)
        lam_der: Weight for FD derivative loss (default: 0.0)
        alpha: Perturbation magnitude for FD (default: 0.001)
        model: Hypernet model (required if enable_fd=True)
        model_input: Model input dict (required if enable_fd=True)
        builder: BatchedINRBuilder for rendering (required if enable_fd=True)

    Returns:
        Dictionary of losses (includes _weight entries for logging curriculum progress)
    """
    # Handle different curriculum learning modes
    recon_scale = 1.0
    if isinstance(cls_weight, CurriculumLossWeights):
        current_cls_weight = cls_weight.get_cls_weight()
        recon_scale = cls_weight.get_recon_scale()
        cls_weight.step()
    elif isinstance(cls_weight, CurriculumClsWeight):
        current_cls_weight = cls_weight.get_weight()
        cls_weight.step()
    else:
        current_cls_weight = cls_weight

    # Compute raw losses (unweighted)
    raw_img_loss = image_mse(mask, model_output, gt)['img_loss']
    raw_latent_loss = latent_loss(model_output)
    raw_hypo_weight_loss = hypo_weight_loss(model_output)

    # Apply recon_scale to reconstruction losses (to counterbalance cls_loss)
    # Note: Don't use torch.tensor() on existing tensors - it breaks the computation graph
    losses = {
        'img_loss': recon_scale * raw_img_loss,
        'latent_loss': recon_scale * kl * raw_latent_loss,
        'hypo_weight_loss': recon_scale * fw * raw_hypo_weight_loss,
        # Log curriculum weights for monitoring (detached, no gradients needed)
        'recon_scale_weight': torch.as_tensor(recon_scale),
        'current_cls_weight': torch.as_tensor(current_cls_weight),
        # Log raw (unweighted) losses for comparison (detached clones)
        'raw_img_loss': raw_img_loss.detach().clone(),
        'raw_latent_loss': raw_latent_loss.detach().clone(),
        'raw_hypo_weight_loss': raw_hypo_weight_loss.detach().clone(),
    }

    # Add classification loss if victim is provided and cls_weight > 0
    if victim is not None and convert_fn is not None and current_cls_weight > 0:
        cls_loss_val, acc = classification_loss(model_output, gt, victim, convert_fn)
        losses['cls_loss'] = current_cls_weight * cls_loss_val
        losses['raw_cls_loss'] = cls_loss_val.detach().clone()
        losses['accuracy'] = torch.as_tensor(acc)

    # Add finite difference derivative loss if enabled
    if enable_fd and lam_der > 0 and model is not None and model_input is not None:
        # Compute FD loss in float32 for numerical stability
        with torch.amp.autocast('cuda', enabled=False):
            hypo_params = model_output['hypo_params']
            # Convert to float32
            hypo_params_f32 = {k: v.float() for k, v in hypo_params.items()}
            model_input_f32 = {k: v.float() if isinstance(v, torch.Tensor) else v for k, v in model_input.items()}
            gt_f32 = {k: v.float() if isinstance(v, torch.Tensor) else v for k, v in gt.items()}

            fd_loss_val = derivative_loss_fd(
                model=model,
                model_input=model_input_f32,
                gt=gt_f32,
                hypo_params=hypo_params_f32,
                alpha=alpha,
                builder=builder,
                convert_fn=convert_fn
            )
            losses['der_loss'] = lam_der * fd_loss_val
            losses['raw_der_loss'] = fd_loss_val.detach().clone()

    return losses


def function_mse(model_output, gt):
    return {'func_loss': ((model_output['model_out'] - gt['func']) ** 2).mean()}


def gradients_mse(model_output, gt):
    # compute gradients on the model
    gradients = gradient(model_output['model_out'], model_output['model_in'])
    # compare them with the ground-truth
    gradients_loss = torch.mean((gradients - gt['gradients']).pow(2).sum(-1))
    return {'gradients_loss': gradients_loss}


def gradients_color_mse(model_output, gt):
    # compute gradients on the model
    gradients_r = gradient(model_output['model_out'][..., 0], model_output['model_in'])
    gradients_g = gradient(model_output['model_out'][..., 1], model_output['model_in'])
    gradients_b = gradient(model_output['model_out'][..., 2], model_output['model_in'])
    gradients = torch.cat((gradients_r, gradients_g, gradients_b), dim=-1)
    # compare them with the ground-truth
    weights = torch.tensor([1e1, 1e1, 1., 1., 1e1, 1e1]).cuda()
    gradients_loss = torch.mean((weights * (gradients[0:2] - gt['gradients']).pow(2)).sum(-1))
    return {'gradients_loss': gradients_loss}


def laplace_mse(model_output, gt):
    # compute laplacian on the model
    laplace = laplace(model_output['model_out'], model_output['model_in'])
    # compare them with the ground truth
    laplace_loss = torch.mean((laplace - gt['laplace']) ** 2)
    return {'laplace_loss': laplace_loss}


def wave_pml(model_output, gt):
    source_boundary_values = gt['source_boundary_values']
    x = model_output['model_in']  # (meta_batch_size, num_points, 3)
    y = model_output['model_out']  # (meta_batch_size, num_points, 1)
    squared_slowness = gt['squared_slowness']
    dirichlet_mask = gt['dirichlet_mask']
    batch_size = x.shape[1]

    du, status = jacobian(y, x)
    dudt = du[..., 0]

    if torch.all(dirichlet_mask):
        diff_constraint_hom = torch.Tensor([0])
    else:
        hess, status = jacobian(du[..., 0, :], x)
        lap = hess[..., 1, 1, None] + hess[..., 2, 2, None]
        dudt2 = hess[..., 0, 0, None]
        diff_constraint_hom = dudt2 - 1 / squared_slowness * lap

    dirichlet = y[dirichlet_mask] - source_boundary_values[dirichlet_mask]
    neumann = dudt[dirichlet_mask]

    return {'dirichlet': torch.abs(dirichlet).sum() * batch_size / 1e1,
            'neumann': torch.abs(neumann).sum() * batch_size / 1e2,
            'diff_constraint_hom': torch.abs(diff_constraint_hom).sum()}


def helmholtz_pml(model_output, gt):
    source_boundary_values = gt['source_boundary_values']

    if 'rec_boundary_values' in gt:
        rec_boundary_values = gt['rec_boundary_values']

    wavenumber = gt['wavenumber'].float()
    x = model_output['model_in']  # (meta_batch_size, num_points, 2)
    y = model_output['model_out']  # (meta_batch_size, num_points, 2)
    squared_slowness = gt['squared_slowness'].repeat(1, 1, y.shape[-1] // 2)
    batch_size = x.shape[1]

    full_waveform_inversion = False
    if 'pretrain' in gt:
        pred_squared_slowness = y[:, :, -1] + 1.
        if torch.all(gt['pretrain'] == -1):
            full_waveform_inversion = True
            pred_squared_slowness = torch.clamp(y[:, :, -1], min=-0.999) + 1.
            squared_slowness_init = torch.stack((torch.ones_like(pred_squared_slowness),
                                                 torch.zeros_like(pred_squared_slowness)), dim=-1)
            squared_slowness = torch.stack((pred_squared_slowness, torch.zeros_like(pred_squared_slowness)), dim=-1)
            squared_slowness = torch.where((torch.abs(x[..., 0, None]) > 0.75) | (torch.abs(x[..., 1, None]) > 0.75),
                                           squared_slowness_init, squared_slowness)
        y = y[:, :, :-1]

    du, status = jacobian(y, x)
    dudx1 = du[..., 0]
    dudx2 = du[..., 1]

    a0 = 5.0

    # let pml extend from -1. to -1 + Lpml and 1 - Lpml to 1.0
    Lpml = 0.5
    dist_west = -torch.clamp(x[..., 0] + (1.0 - Lpml), max=0)
    dist_east = torch.clamp(x[..., 0] - (1.0 - Lpml), min=0)
    dist_south = -torch.clamp(x[..., 1] + (1.0 - Lpml), max=0)
    dist_north = torch.clamp(x[..., 1] - (1.0 - Lpml), min=0)

    sx = wavenumber * a0 * ((dist_west / Lpml) ** 2 + (dist_east / Lpml) ** 2)[..., None]
    sy = wavenumber * a0 * ((dist_north / Lpml) ** 2 + (dist_south / Lpml) ** 2)[..., None]

    ex = torch.cat((torch.ones_like(sx), -sx / wavenumber), dim=-1)
    ey = torch.cat((torch.ones_like(sy), -sy / wavenumber), dim=-1)

    A = compl_div(ey, ex).repeat(1, 1, dudx1.shape[-1] // 2)
    B = compl_div(ex, ey).repeat(1, 1, dudx1.shape[-1] // 2)
    C = compl_mul(ex, ey).repeat(1, 1, dudx1.shape[-1] // 2)

    a, _ = jacobian(compl_mul(A, dudx1), x)
    b, _ = jacobian(compl_mul(B, dudx2), x)

    a = a[..., 0]
    b = b[..., 1]
    c = compl_mul(compl_mul(C, squared_slowness), wavenumber ** 2 * y)

    diff_constraint_hom = a + b + c
    diff_constraint_on = torch.where(source_boundary_values != 0.,
                                     diff_constraint_hom - source_boundary_values,
                                     torch.zeros_like(diff_constraint_hom))
    diff_constraint_off = torch.where(source_boundary_values == 0.,
                                      diff_constraint_hom,
                                      torch.zeros_like(diff_constraint_hom))
    if full_waveform_inversion:
        data_term = torch.where(rec_boundary_values != 0, y - rec_boundary_values, torch.Tensor([0.]).cuda())
    else:
        data_term = torch.Tensor([0.])

        if 'pretrain' in gt:  # we are not trying to solve for velocity
            data_term = pred_squared_slowness - squared_slowness[..., 0]

    return {'diff_constraint_on': torch.abs(diff_constraint_on).sum() * batch_size / 1e3,
            'diff_constraint_off': torch.abs(diff_constraint_off).sum(),
            'data_term': torch.abs(data_term).sum() * batch_size / 1}


def sdf(model_output, gt):
    '''
       x: batch of input coordinates
       y: usually the output of the trial_soln function
       '''
    gt_sdf = gt['sdf']
    gt_normals = gt['normals']

    coords = model_output['model_in']
    pred_sdf = model_output['model_out']

    gradient = gradient(pred_sdf, coords)

    # Wherever boundary_values is not equal to zero, we interpret it as a boundary constraint.
    sdf_constraint = torch.where(gt_sdf != -1, pred_sdf, torch.zeros_like(pred_sdf))
    inter_constraint = torch.where(gt_sdf != -1, torch.zeros_like(pred_sdf), torch.exp(-1e2 * torch.abs(pred_sdf)))
    normal_constraint = torch.where(gt_sdf != -1, 1 - F.cosine_similarity(gradient, gt_normals, dim=-1)[..., None],
                                    torch.zeros_like(gradient[..., :1]))
    grad_constraint = torch.abs(gradient.norm(dim=-1) - 1)
    # Exp      # Lapl
    # -----------------
    return {'sdf': torch.abs(sdf_constraint).mean() * 3e3,  # 1e4      # 3e3
            'inter': inter_constraint.mean() * 1e2,  # 1e2                   # 1e3
            'normal_constraint': normal_constraint.mean() * 1e2,  # 1e2
            'grad_constraint': grad_constraint.mean() * 5e1}  # 1e1      # 5e1

# inter = 3e3 for ReLU-PE
