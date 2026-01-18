import os
from typing import Optional
from collections import OrderedDict

from .dataio import *
from .meta_modules import *
from .utils import *
from .training import *
from .loss_functions import *
from .loss_functions import CurriculumClsWeight, CurriculumLossWeights

from torch.utils.data import DataLoader
import configargparse
from functools import partial

from utils.wandb_manager import WandbManager
from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures


class LossFnWithModelInput:
    """Wrapper to inject model_input into loss_fn that only expects (model_output, gt)."""
    def __init__(self, base_loss_fn):
        self.base_loss_fn = base_loss_fn
        self.model_input = None

    def set_model_input(self, model_input):
        self.model_input = model_input

    def __call__(self, model_output, gt):
        return self.base_loss_fn(model_output, gt, model_input=self.model_input)


def convert_hypo_params_to_wsfeat(hypo_params, device='cuda'):
    """
    Vectorized conversion of hypo_params to WeightSpaceFeatures.

    Args:
        hypo_params: OrderedDict from hypernet, keys like 'net.0.0.weight', values shape (B, ...)
        device: Device for the output tensors

    Returns:
        WeightSpaceFeatures object
    """
    weights = []
    biases = []

    keys = list(hypo_params.keys())
    i = 0
    while i < len(keys):
        # Weight: add channel dimension (B, ...) -> (B, 1, ...)
        weight = hypo_params[keys[i]].unsqueeze(1)
        weights.append(weight)
        i += 1
        # Bias: add channel dimension (B, ...) -> (B, 1, ...)
        bias = hypo_params[keys[i]].unsqueeze(1)
        biases.append(bias)
        i += 1

    wsfeat = WeightSpaceFeatures(tuple(weights), tuple(biases))
    return wsfeat.to(device) if device else wsfeat


def main(dataset_name,
         conv_encoder=True,
         batch_size=128,
         lr=5e-5,
         num_epochs=401,
         kl_weight=1e-1,
         fw_weight=1e2,
         cls_weight=1.0,
         train_sparsity_range=[1024, 1024],
         epochs_til_ckpt=10,
         steps_til_summary=1000,
         base_path=None,
         victim=None,
         wandb_manager: Optional[WandbManager] = None,
         enable_fd=False,
         lam_der=0.0,
         alpha=0.001,
         **kwargs,
     ):
     """
     Train hypernet for image-to-INR mapping.

     Args:
         dataset_name: 'mnist', 'fashion', or 'cifar'
         conv_encoder: Use convolutional encoder (default True)
         batch_size: Training batch size
         lr: Learning rate
         num_epochs: Number of training epochs
         kl_weight: Weight for latent regularization loss
         fw_weight: Weight for hypo-weight regularization loss
         cls_weight: Weight for classification loss through victim model
         train_sparsity_range: Sparsity range for training
         epochs_til_ckpt: Epochs between checkpoints
         steps_til_summary: Steps between summaries
         base_path: Base data path
         victim: VictimWrapper for classification loss (optional but recommended)
         wandb_manager: WandbManager for logging
         enable_fd: Enable finite difference derivative loss (default: False)
         lam_der: Weight for FD derivative loss (default: 0.0)
         alpha: Perturbation magnitude for FD (default: 0.001)
         **kwargs: Additional arguments (inr_hidden_layers, inr_hidden_features, exp_ckpt_path)
     """
     inr_hidden_layers = kwargs.pop("inr_hidden_layers", 1)
     inr_hidden_features = kwargs.pop("inr_hidden_features", 32)
     # inr_first_omega_0 = kwargs.pop("inr_first_omega_0", 30.0)
     exp_ckpt_path = kwargs.get('exp_ckpt_path', None)
     # data_path = kwargs.get('data_root_dir', None)

     # Log whether victim is provided
     if victim is not None:
          print(f"Training hypernet with classification loss (cls_weight={cls_weight})")
          victim.eval()
     else:
          print("Training hypernet WITHOUT classification loss (victim-agnostic mode)")
          if cls_weight > 0:
               print(f"Warning: cls_weight={cls_weight} but no victim provided. Classification loss will be skipped.")

     # assert opt.dataset == 'celeba_32x32'
     gmode = 'conv_cnp'  # if conv_encoder else 'cnp'
     data_path = os.path.join(base_path, "raw")
     coord_dataset = GeneralImages(split='train', dataname=dataset_name, data_path=data_path, downsampled=True)
     # generalization_dataset = ImageGeneralizationWrapper(coord_dataset,
     #                                                        train_sparsity_range=train_sparsity_range,
     #                                                        generalization_mode=gmode)
     image_resolution = coord_dataset.sidelength
     img_channels = coord_dataset.img_channels

     dataloader = DataLoader(coord_dataset, shuffle=True, batch_size=batch_size, pin_memory=True, num_workers=4)
     # if opt.conv_encoder:
     model = ConvolutionalNeuralProcessImplicit2DHypernet(in_features=img_channels, # coord
                                                          out_features=img_channels,
                                                          image_resolution=image_resolution,
                                                          hidden_features=inr_hidden_features,
                                                          num_hidden_layers=inr_hidden_layers
                                                          )
     model.cuda()
     print(f"model params: {sum([p.numel() for p in model.parameters()]) / 1000000} M  ")

     if os.path.exists(os.path.join(exp_ckpt_path, "checkpoints", "model_final.pth")):
          state_dict = torch.load(os.path.join(exp_ckpt_path, "checkpoints", "model_final.pth"), weights_only=False)
          model.load_state_dict(state_dict)
          print(f"Loaded model from {os.path.join(exp_ckpt_path, 'checkpoints', 'model_final.pth')}")
          model.eval()
          return model
     else:
          print(f"No model found at {os.path.join(exp_ckpt_path, 'checkpoints', 'model_final.pth')}, thus training from scratch")

     # Define the loss function
     # Create convert function for classification loss
     convert_fn = partial(convert_hypo_params_to_wsfeat, device='cuda') if victim is not None else None

     # Create INR builder for FD loss (if enabled)
     builder = None
     if enable_fd and lam_der > 0:
          from attacks.utils import BatchedINRBuilder
          inr_first_omega_0 = kwargs.get("inr_first_omega_0", 30.0)
          size = 32 if dataset_name == 'cifar' else 28
          c_out = 3 if dataset_name == 'cifar' else 1
          builder = BatchedINRBuilder(
               sidelen=size,
               hidden_features=inr_hidden_features,
               hidden_layers=inr_hidden_layers,
               first_omega_0=inr_first_omega_0,
               hidden_omega_0=inr_first_omega_0,
               c_out=c_out,
               steps=5000,
               lr=5e-4,
               amp=True,
               device='cuda',
          )
          print(f"[FD] Finite difference derivative loss enabled:")
          print(f"  - lam_der: {lam_der}")
          print(f"  - alpha: {alpha}")

     # Check for curriculum learning option
     use_curriculum = kwargs.get('use_curriculum', True)  # Default: use curriculum
     curriculum_delay_epochs = kwargs.get('curriculum_delay_epochs', 50)  # Delay before cls_loss starts
     curriculum_warmup_epochs = kwargs.get('curriculum_warmup_epochs', 10)  # Epochs to ramp up cls_loss
     recon_scale_factor = kwargs.get('recon_scale_factor', 1.0)  # Scale factor for recon losses when cls starts
     lr_decay_factor = kwargs.get('lr_decay_factor', 0.1)  # LR decay factor when cls starts (0.1 = 10x smaller)

     # Use loss with classification if victim is provided
     if victim is not None and cls_weight > 0:
          if use_curriculum:
               # Curriculum learning: delay cls_loss, then ramp up gradually
               steps_per_epoch = len(coord_dataset) // batch_size
               delay_steps = curriculum_delay_epochs * steps_per_epoch
               warmup_steps = curriculum_warmup_epochs * steps_per_epoch

               if recon_scale_factor > 1.0:
                    # Use CurriculumLossWeights: scale up recon losses to counterbalance cls_loss
                    curriculum_weights = CurriculumLossWeights(
                         cls_weight=cls_weight,
                         delay_steps=delay_steps,
                         recon_scale_factor=recon_scale_factor,
                         warmup_steps=warmup_steps
                    )
                    print(f"Using curriculum learning with recon scaling:")
                    print(f"  - Delay: {curriculum_delay_epochs} epochs ({delay_steps} steps)")
                    print(f"  - Warmup: {curriculum_warmup_epochs} epochs ({warmup_steps} steps)")
                    print(f"  - cls_weight: {cls_weight}")
                    print(f"  - recon_scale_factor: {recon_scale_factor}x (applied to img/kl/fw after delay)")
                    base_loss_fn = partial(image_hypernetwork_loss_with_cls, None, kl_weight, fw_weight, curriculum_weights,
                                          victim=victim, convert_fn=convert_fn,
                                          enable_fd=enable_fd, lam_der=lam_der, alpha=alpha,
                                          model=model, builder=builder)
                    if enable_fd:
                        loss_fn = LossFnWithModelInput(base_loss_fn)
                    else:
                        loss_fn = base_loss_fn
               else:
                    # Use CurriculumClsWeight: only ramp up cls_weight
                    curriculum_cls_weight = CurriculumClsWeight(
                         target_weight=cls_weight,
                         warmup_steps=warmup_steps,
                         delay_steps=delay_steps
                    )
                    print(f"Using curriculum learning for cls_loss:")
                    print(f"  - Delay: {curriculum_delay_epochs} epochs ({delay_steps} steps)")
                    print(f"  - Warmup: {curriculum_warmup_epochs} epochs ({warmup_steps} steps)")
                    print(f"  - Target cls_weight: {cls_weight}")
                    base_loss_fn = partial(image_hypernetwork_loss_with_cls, None, kl_weight, fw_weight, curriculum_cls_weight,
                                          victim=victim, convert_fn=convert_fn,
                                          enable_fd=enable_fd, lam_der=lam_der, alpha=alpha,
                                          model=model, builder=builder)
                    if enable_fd:
                        loss_fn = LossFnWithModelInput(base_loss_fn)
                    else:
                        loss_fn = base_loss_fn
          else:
               base_loss_fn = partial(image_hypernetwork_loss_with_cls, None, kl_weight, fw_weight, cls_weight,
                                     victim=victim, convert_fn=convert_fn,
                                     enable_fd=enable_fd, lam_der=lam_der, alpha=alpha,
                                     model=model, builder=builder)
               if enable_fd:
                   loss_fn = LossFnWithModelInput(base_loss_fn)
               else:
                   loss_fn = base_loss_fn
     else:
          loss_fn = partial(image_hypernetwork_loss, None, kl_weight, fw_weight)

     summary_fn = partial(write_image_summary_small, image_resolution, None)

     root_path = exp_ckpt_path

     # Set early stopping and LR decay to start when cls_loss begins (if using curriculum)
     if use_curriculum and victim is not None and cls_weight > 0:
          early_stopping_start = curriculum_delay_epochs
          lr_decay_epoch = curriculum_delay_epochs
          print(f"Early stopping will start at epoch {early_stopping_start} (when cls_loss begins)")
          print(f"LR will decay by {lr_decay_factor}x at epoch {lr_decay_epoch}")
     else:
          early_stopping_start = 0
          lr_decay_epoch = None

     model = train(model=model,
                    train_dataloader=dataloader,
                    epochs=num_epochs,
                    lr=lr,
                    steps_til_summary=steps_til_summary,
                    epochs_til_checkpoint=epochs_til_ckpt,
                    model_dir=root_path,
                    loss_fn=loss_fn,
                    summary_fn=summary_fn,
                    clip_grad=True,
                    wandb_manager=wandb_manager,
                    image_resolution=image_resolution,
                    epochs_til_image_log=10,
                    early_stopping_start_epoch=early_stopping_start,
                    lr_decay_epoch=lr_decay_epoch,
                    lr_decay_factor=lr_decay_factor,
                    enable_fd=enable_fd,
                    alpha=alpha,
                    builder=builder,
                    convert_fn=convert_fn)
     return model

if __name__ == "__main__":
     p = configargparse.ArgumentParser()
     p.add('-c', '--config_filepath', required=False, is_config_file=True, help='Path to config file.')

     p.add_argument('--logging_root', type=str, default='./logs', help='root for logging')
     p.add_argument('--experiment_name', type=str, required=True,
                    help='Name of subdirectory in logging_root where summaries and checkpoints will be saved.')

     # General training options
     p.add_argument('--batch_size', type=int, default=100)
     p.add_argument('--lr', type=float, default=5e-5, help='learning rate. default=5e-5')
     p.add_argument('--num_epochs', type=int, default=401,
                    help='Number of epochs to train for.')
     p.add_argument('--kl_weight', type=float, default=1e-1,
                    help='Weight for l2 loss term on code vectors z (lambda_latent in paper).')
     p.add_argument('--fw_weight', type=float, default=1e2,
                    help='Weight for the l2 loss term on the weights of the sine network')
     p.add_argument('--train_sparsity_range', type=int, nargs='+', default=[10, 200],
                    help='Two integers: lowest number of sparse pixels sampled followed by highest number of sparse'
                         'pixels sampled when training the conditional neural process')

     p.add_argument('--epochs_til_ckpt', type=int, default=10,
                    help='Time interval in seconds until checkpoint is saved.')
     p.add_argument('--steps_til_summary', type=int, default=1000,
                    help='Time interval in seconds until tensorboard summary is saved.')

     p.add_argument('--dataset_name', type=str, default='cifar',
                    help='Time interval in seconds until tensorboard summary is saved.')
     p.add_argument('--model_type', type=str, default='sine',
                    help='Nonlinearity for the hypo-network module')

     p.add_argument('--checkpoint_path', default=None, help='Checkpoint to trained model.')

     p.add_argument('--conv_encoder', action='store_true', default=False, help='Use convolutional encoder process')
     opt = p.parse_args()

     main(**opt)
