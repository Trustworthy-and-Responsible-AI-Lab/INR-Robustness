import os
from .dataio import *
from .meta_modules import *
from .utils import *
from .training import *
from .loss_functions import *

from torch.utils.data import DataLoader
import configargparse
from functools import partial

def main(dataset_name,
         conv_encoder=True,
         batch_size=256,
         lr=5e-5,
         num_epochs=401,
         kl_weight=1e-1,
         fw_weight=1e2,
         train_sparsity_range=[1024, 1024],
         epochs_til_ckpt=10,
         steps_til_summary=1000,
         base_path=None,
         **kwargs,
     ):

     inr_hidden_layers = kwargs.pop("inr_hidden_layers", 1)
     inr_hidden_features = kwargs.pop("inr_hidden_features", 32)
     # inr_first_omega_0 = kwargs.pop("inr_first_omega_0", 30.0)
     exp_ckpt_path = kwargs.get('exp_ckpt_path', None)
     # data_path = kwargs.get('data_root_dir', None)

     # assert opt.dataset == 'celeba_32x32'
     gmode = 'conv_cnp'  # if conv_encoder else 'cnp'
     data_path = os.path.join(base_path, "raw")
     coord_dataset = GeneralImages(split='train', dataname=dataset_name, data_path=data_path, downsampled=True)
     # generalization_dataset = ImageGeneralizationWrapper(coord_dataset,
     #                                                        train_sparsity_range=train_sparsity_range,
     #                                                        generalization_mode=gmode)
     image_resolution = coord_dataset.sidelength
     img_channels = coord_dataset.img_channels

     dataloader = DataLoader(coord_dataset, shuffle=True, batch_size=batch_size, pin_memory=True, num_workers=0)
     # if opt.conv_encoder:
     model = ConvolutionalNeuralProcessImplicit2DHypernet(in_features=img_channels, # coord
                                                          out_features=img_channels,
                                                          image_resolution=image_resolution,
                                                          hidden_features=inr_hidden_features,
                                                          num_hidden_layers=inr_hidden_layers
                                                          )
     model.cuda()
     print(f"model params: {sum([p.numel() for p in model.parameters()]) / 1000000} M  ")

     if os.path.exists(os.path.join(exp_ckpt_path, "model_final.pth")):
          state_dict = torch.load(os.path.join(exp_ckpt_path, "model_final.pth"), weights_only=False)
          model.load_state_dict(state_dict)
          print(f"Loaded model from {os.path.join(exp_ckpt_path, 'model_final.pth')}")
          model.eval()
          return model
     else:
          print(f"No model found at {os.path.join(exp_ckpt_path, 'model_final.pth')}, thus training from scratch")
          
     # Define the loss
     loss_fn = partial(image_hypernetwork_loss, None, kl_weight, fw_weight)
     summary_fn = partial(write_image_summary_small, image_resolution, None)

     root_path = exp_ckpt_path

     model = train(model=model, 
                    train_dataloader=dataloader, 
                    epochs=num_epochs, 
                    lr=lr,
                    steps_til_summary=steps_til_summary, 
                    epochs_til_checkpoint=epochs_til_ckpt,
                    model_dir=root_path, 
                    loss_fn=loss_fn, 
                    summary_fn=summary_fn, 
                    clip_grad=True)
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
