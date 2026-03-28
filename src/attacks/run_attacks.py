import os
import time
import torch
from typing import Any, Dict, Optional
from torch.utils.data import DataLoader
from basemodels.utils.nfn.data_utils import get_SirenAdnOriginalDataset, get_SirenOriginalAndEmbeddingDataset
from basemodels.utils.nfn.siren_utils import get_batch_inr
from basemodels.model_loading import load_victim_model
from basemodels.model_loading import load_transfer as run_train_transfer_surrogate

from basemodels.training import *

from utils.wandb_manager import WandbManager
from utils.path_config import PathConfig

from attacks.utils import BatchedINRBuilder, SPLIT_POINTS
from attacks.mwt_e2e_attack import main as run_end_to_end_attack
from attacks.hypernet.train_hypernet.train_img_neural_process import main as run_train_hypernet
from attacks.surrogate.train_surrogate import main as run_train_surrogate

from attacks.attack_methods import (
    run_pgd,
    run_pgd_against_surrogate,
    run_image_gaussian_attack,
    run_inr_perturbation_attack,
    run_inr_pgd,
    run_embedding_pgd,
    run_evaluate_classifiers,
)

# Defense imports
from defences import (
    # create_defended_model,
    # DiffusionDenoiser,
    # DiffusionConfig,
    # create_diffusion_defense,
    adversarial_training
)

class Attacks:

    # Supported configurations
    SUPPORTED_MODELS = ["nft", "nft_fixed", "nft_random", "nfn", "nfn_fixed", "nfn_random", "scalegmn", "scalegmn_aug", "scalegmn_fixed", "mwt", "dws", "dws_aug", "dws_fixed", "inr2vec", "inr2vec_aug", "inr2vec_random", "mlp_fixed", "mlp_aug", "mlp_random", "mlp_random_2"]
    SUPPORTED_ATTACK_TYPES = ["gaussian", "transfer", "e2e", "i2i", "i2i-hypernet", "i2e-fd", "i2e-naive", "i2i-fd", "i2i-naive"]
    SUPPORTED_ATTACK_SPACES = ["image", "inr", "embedding"]
    SUPPORTED_DATASETS = ["mnist", "fashion", "cifar"]
    SUPPORTED_DEFENSES = ["gaussian_noise", "diffusion", "embedding_at", "inr_at", "adversarial", None]

    def __init__(self,
                 attack_space: str,
                 attack_type: str,
                 dataset_name: str,
                 victim_model: str,
                 base_path: str,
                 wandb_manager: Optional[WandbManager] = None,
                 defense_config: Optional[Dict[str, Any]] = None,
        ):

        self.attack_space = attack_space
        self.attack_type = attack_type
        self.dataset_name = dataset_name
        self.victim_model = victim_model
        self.base_path = base_path
        self.path_config = PathConfig(base_path=base_path)

        self.wandb = wandb_manager

        # Defense configuration
        self.defense_config = defense_config
        self.defense_enabled = defense_config is not None and defense_config.get("enabled", False)
        self.defense_type = defense_config.get("type") if defense_config else None
        self.defense_params = defense_config.get("params", {}) if defense_config else {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Generate attack name for logging
        self.attack_name = f"{self.attack_space}_{self.attack_type}_{self.dataset_name}_{self.victim_model}_{time.strftime('%m%d_%H%M%S')}"
        self.exp_plot_path = self.path_config.get_attack_plot_dir(
            attack_type=self.attack_type,
            dataset=self.dataset_name,
            victim_model=self.victim_model,
        )
        self.inr_config = None
        self.custom_siren_path = None
        self.ddp_info = None

    def get_siren_path(self):
        """Get SIREN path (custom or INR-config-aware default)."""
        if self.custom_siren_path:
            return self.custom_siren_path
        if self.inr_config is not None:
            return self.inr_config.get_inr_path(self.base_path, self.dataset_name)
        return os.path.join(self.base_path, "sirens", f"siren_{self.dataset_name}_wts")
    
    def set_defense_config(self, defense_config: Dict[str, Any]):

        self.defense_config = defense_config
        self.defense_enabled = defense_config.get("enabled", False)
        self.defense_type = defense_config.get("type")
        self.defense_params = defense_config.get("params", {})

        if self.defense_type and self.defense_type not in self.SUPPORTED_DEFENSES:
            raise ValueError(f"Unsupported defense type: {self.defense_type}. "
                           f"Choose from {self.SUPPORTED_DEFENSES}")

    def ensure_basemodel_trained(self, **kwargs) -> Optional[Dict[str, str]]:

        ckpt_path = self.path_config.get_basemodel_checkpoint(
            model=self.victim_model,
            dataset=self.dataset_name,
            inr_config=self.inr_config,
            latent_dim=kwargs.get('latent_dim', 256),
            defense_type=self.defense_type if self.defense_enabled else None,
            defense_params=self.defense_params if self.defense_enabled else None
        )

        basemodel_path = ckpt_path['basemodel']
        classifier_ckpt_path = ckpt_path.get('classifier', None)
        if os.path.exists(basemodel_path):
            if classifier_ckpt_path is not None:
                if not os.path.exists(classifier_ckpt_path) and not kwargs.get('resume_training', False):
                    print(f"{self.victim_model.upper()} encoder checkpoint found: {ckpt_path}")
                    print(f"But classifier checkpoint missing: {classifier_ckpt_path}")
                    print(f"Training classifier only...")
                    kwargs['train_encoder'] = False
                    kwargs['train_classifier'] = True
                elif kwargs.get('resume_training', False):
                    if not os.path.exists(classifier_ckpt_path):
                        print(f"Resuming training {self.victim_model.upper()} encoder: {ckpt_path}")
                        print(f"Classifier checkpoint missing: {classifier_ckpt_path}")
                        print(f"Training both encoder and classifier...")
                        kwargs['train_encoder'] = True
                        kwargs['train_classifier'] = True
                    else:
                        print(f"Resuming training {self.victim_model.upper()} encoder: {ckpt_path}")
                else: 
                    print(f"Base model checkpoint found: {ckpt_path}")
                    return ckpt_path
            elif kwargs.get('resume_training', False):
                print(f"Resuming training {self.victim_model.upper()} encoder: {ckpt_path}")
                kwargs['train_encoder'] = True
            else:
                print(f"Base model checkpoint found: {ckpt_path}")
                return ckpt_path
        else:
            print(f"Base model checkpoint NOT found: {ckpt_path}")
        # print(f"Training {self.victim_model.upper()} for {self.dataset_name}...")

        print(f"INR config: depth={self.inr_config.depth} width={self.inr_config.width} scale={self.inr_config.scale}")

        try:
            if self.defense_enabled:
                adv_result = self.train_adversarial(**kwargs)
                result = {"model_type": adv_result["model_type"],
                          "status": adv_result["status"]}
                if self.victim_model in ["nft", "inr2vec"]:
                    result['checkpoint'] = {"encoder": basemodel_path, "classifier": adv_result["checkpoint"]} 
                else: 
                    result['checkpoint'] = adv_result["checkpoint"]
            else:
                result = self.train_basemodel(**kwargs)
            # Check if training succeeded by checking result status and checkpoint existence
            if result.get("status") == "failed":
                print(f"Base model training failed: {result.get('error', 'Unknown error')}")
                return None
            # Double-check checkpoint actually exists after training
            if isinstance(result, dict):
                if not os.path.exists(result['checkpoint']['encoder']) or not os.path.exists(result['checkpoint']['classifier']):
                    print(f"Training completed but one or more checkpoints not found at: {result['checkpoint']}")
                    return None
            else:
                if not os.path.exists(result.get('checkpoint')):
                    print(f"Training completed but checkpoint not found at: {result.get('checkpoint')}")
                    return None
            print(f"Base model training completed. Checkpoint saved to: {result.get('checkpoint')}")
            return ckpt_path
        except Exception as e:
            print(f"Failed to train base model: {e}")
            return None

    # def get_diffusion_denoiser(self) -> Optional[DiffusionDenoiser]:
    #     """Get diffusion denoiser if defense is configured.

    #     Returns:
    #         DiffusionDenoiser instance or None
    #     """
    #     if not self.defense_enabled or self.defense_type != "diffusion":
    #         return None

    #     config = DiffusionConfig(
    #         timestep=self.defense_params.get("timestep", 100),
    #         multistep=self.defense_params.get("multistep", False),
    #         ddim_steps=self.defense_params.get("ddim_steps", 10),
    #         mode=self.defense_params.get("mode", "denoise_only"),
    #         model_path=self.defense_params.get("model_path"),
    #     )

    #     return DiffusionDenoiser(
    #         dataset=self.dataset_name,
    #         config=config,
    #         device=str(self.device),
    #     )

    # def _load_surrogate_for_defense(self, testloader: DataLoader) -> tuple:
    #     """
    #     Load surrogate model for diffusion defense with surrogate mode.

    #     Returns:
    #         Tuple of (surrogate, weight_shapes, bias_shapes) or (None, None, None) if not available
    #     """
    #     from src.attacks.surrogate.train_surrogate import I2IMLP, get_inr_param_count_from_shapes
    #     from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures

    #     side = 32 if self.dataset_name == "cifar" else 28
    #     c_out = 3 if self.dataset_name == "cifar" else 1

    #     # Get weight/bias shapes from first batch
    #     first_batch = next(iter(testloader))
    #     # first_batch[1] is the INR weights tuple: (weights_tuple, biases_tuple)
    #     sample_wsfeat = WeightSpaceFeatures(*first_batch[1]).to("cpu")
    #     weight_shapes = [tuple(w.shape[1:]) for w in sample_wsfeat.weights]
    #     bias_shapes = [tuple(b.shape[1:]) for b in sample_wsfeat.biases]

    #     total_params = get_inr_param_count_from_shapes(weight_shapes, bias_shapes)

    #     # Create surrogate model
    #     surrogate = I2IMLP(
    #         in_features=c_out * side * side,
    #         out_features=total_params,
    #         hidden_features=512,
    #         hidden_layers=3,
    #     ).to(self.device)

    #     # Try to load pre-trained surrogate
    #     surrogate_dir = self.path_config.get_attack_checkpoint_dir(
    #         attack_type="i2i-naive",
    #         dataset=self.dataset_name,
    #         victim_model=self.victim_model,
    #         inr_params=self.inr_config,
    #     )
    #     surrogate_ckpt = os.path.join(surrogate_dir, "best_surrogate.pt")
    #     if os.path.exists(surrogate_ckpt):
    #         print(f"Loading surrogate for defense from {surrogate_ckpt}")
    #         surrogate.load_state_dict(torch.load(surrogate_ckpt, weights_only=False, map_location=self.device))
    #         surrogate.eval()
    #         return surrogate, weight_shapes, bias_shapes
    #     else:
    #         print(f"Warning: Surrogate not found at {surrogate_ckpt}")
    #         print("Cannot use surrogate defense mode without trained surrogate.")
    #         print("Falling back to denoise_only mode (using pre-computed INR weights).")
    #         return None, None, None


    def get_result_dict(self, result: Any = None) -> Dict[str, Any]:
        """Standardize result format across all attack types.

        Converts various attack result formats into a unified dictionary
        schema for centralized results tracking.

        Args:
            result: Raw result from run() method (dict or None)

        Returns:
            Standardized result dictionary with keys:
                - clean_acc: float
                - adv_acc: float
                - total: int (total samples)
                - eps: float (optional)
                - steps: int (optional)
                - gamma: float (optional)
                - status: str ('success' or 'failed')
        """
        if result is None:
            result = {}

        standardized = result
        for key in ["error_msg", "checkpoint_path", "training_time_sec", "attack_time_sec"]:
            if key in result:
                standardized[key] = result[key]

        return standardized

    def train_basemodel(
        self,
        model_type: str = None,
        # gpu_ids: List[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        
        model_type = model_type or self.victim_model
        is_main = self.ddp_info['rank'] == 0
        if is_main:
            print(f"\n{'='*60}")
            print(f"Training {model_type.upper()} on {self.dataset_name.upper()}")
            print(f"{'='*60}\n")

        training_func_map = {
            "nfn": train_nfn,
            "nft": train_nft,
            "scalegmn": train_scalegmn,
            "mwt": train_mwt,
            "dws": train_dws,
            "inr2vec": train_inr2vec,
            "mlp": train_mlp,
        }

        try:
            result = training_func_map[model_type.split("_")[0]](
                dataset_name=self.dataset_name,
                base_path=self.base_path,
                **kwargs
            )
            if is_main:
                print(f"\n{'='*60}")
                print(f"Training completed for {model_type.upper()}")
            if isinstance(result, dict):
                for key, path in result.items():
                    if is_main: print(f"  {key}: {path}")
            else:
                print(f"  Checkpoint: {result}")
            if is_main: print(f"{'='*60}\n")
            return {"model_type": model_type, "checkpoint": result, "status": "success"}

        except Exception as e:
            if is_main: print(f"Training failed for {model_type}: {e}")
            import traceback
            traceback.print_exc()
            return {"model_type": model_type, "error": str(e), "status": "failed"}
        
    def train_adversarial(
        self,
        model_type: str = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        kwargs['attack_space'] = 'image' if self.defense_type == "inr_at" else 'embedding'

        model_type = model_type or self.victim_model
        is_main = self.ddp_info['rank'] == 0
        if is_main:
            print(f"\n{'='*60}")
            print(f"Training Adversarial {model_type.upper()} on {self.dataset_name.upper()}")
            print(f"{'='*60}\n")

        try:
            result = adversarial_training(
                dataset_name=self.dataset_name,
                device=self.device,
                at_type=self.defense_type,
                params=self.defense_params,
                **kwargs
            )
            if is_main:
                print(f"\n{'='*60}")
                print(f"Training completed for {model_type.upper()}")
            if isinstance(result, dict):
                for key, path in result.items():
                    if is_main: print(f"  {key}: {path}")
            else:
                print(f"  Checkpoint: {result}")
            if is_main: print(f"{'='*60}\n")
            return {"model_type": model_type, "checkpoint": result, "status": "success"}

        except Exception as e:
            if is_main: print(f"Training failed for {model_type}: {e}")
            import traceback
            traceback.print_exc()
            return {"model_type": model_type, "error": str(e), "status": "failed"}

    
    # def train_defense(
    #     self,
    #     defense_type: str = None,
    #     **kwargs: Any,
    # ) -> Dict[str, Any]:

    #     if defense_type is None:
    #         raise ValueError(
    #             "defense_type must be specified. "
    #             f"Supported types: 'adversarial', 'embedding_at', 'inr_at', 'diffusion'"
    #         )

    #     print(f"\n{'='*60}")
    #     print(f"Training defense: {defense_type.upper()}")
    #     print(f"Dataset: {self.dataset_name.upper()}, Base model: {self.victim_model.upper()}")
    #     print(f"{'='*60}\n")

    #     kwargs['inr_config'] = self.inr_config
    #     kwargs['siren_path'] = self.inr_config.get_inr_path(self.base_path, self.dataset_name)
    #     kwargs['prefix'] = self.inr_config.prefix

    #     # Pass wandb manager if available
    #     if hasattr(self, 'wandb_manager') and self.wandb_manager is not None:
    #         kwargs['wandb_manager'] = self.wandb_manager

    #     try:
    #         if defense_type in ('adversarial', 'embedding_at'):
    #             result = self.train_adversarial(
    #                 dataset_name=self.dataset_name,
    #                 base_path=self.base_path,
    #                 victim_model=self.victim_model,
    #                 at_type='embedding',
    #                 attack_type=self.attack_type,
    #                 **kwargs
    #             )
    #         elif defense_type == 'inr_at':
    #             result = self.train_adversarial(
    #                 dataset_name=self.dataset_name,
    #                 base_path=self.base_path,
    #                 victim_model=self.victim_model,
    #                 at_type='inr',
    #                 attack_type=self.attack_type,
    #                 **kwargs
    #             )
    #         elif defense_type == 'diffusion':
    #             result = train_diffusion(
    #                 dataset_name=self.dataset_name,
    #                 base_path=self.base_path,
    #                 **kwargs
    #             )
    #         else:
    #             raise ValueError(
    #                 f"Unknown defense_type: {defense_type}. "
    #                 f"Supported: 'adversarial', 'embedding_at', 'inr_at', 'diffusion'"
    #             )

    #         print(f"\n{'='*60}")
    #         print(f"Defense training completed: {defense_type.upper()}")
    #         if isinstance(result, dict):
    #             for key, value in result.items():
    #                 print(f"  {key}: {value}")
    #         print(f"{'='*60}\n")

    #         return {"defense_type": defense_type, "result": result, "status": "success"}

    #     except Exception as e:
    #         print(f"Defense training failed for {defense_type}: {e}")
    #         import traceback
    #         traceback.print_exc()
    #         return {"defense_type": defense_type, "error": str(e), "status": "failed"}

    # def evaluate_with_defense(
    #     self,
    #     defense_type: str,
    #     defense_checkpoint: str = None,
    #     attack_type: str = None,
    #     **kwargs: Any,
    # ) -> Dict[str, Any]:

    #     from torch.utils.data import DataLoader
    #     from basemodels.utils.nfn.data_utils import get_SirenAdnOriginalDataset
    #     from basemodels.utils.nfn.nfn.common import WeightSpaceFeatures

    #     attack_type = attack_type or self.attack_type

    #     print(f"\n{'='*60}")
    #     print(f"Evaluating defense: {defense_type.upper()}")
    #     print(f"Dataset: {self.dataset_name.upper()}, Attack: {attack_type.upper()}")
    #     print(f"{'='*60}\n")

    #     # Setup test dataset
    #     siren_path = self.get_siren_path()
    #     data_path = os.path.join(self.base_path, "raw")
    #     split_points = {"mnist": [55000, 60000], "fashion": [55000, 60000], "cifar": [45000, 50000]}
    #     dataset_split_points = split_points.get(self.dataset_name, [55000, 60000])
    #     siren_prefix = self.inr_config.prefix if self.inr_config else None

    #     test_dataset = get_SirenAdnOriginalDataset(
    #         siren_path=siren_path,
    #         siren_prefix=siren_prefix,
    #         data_path=data_path,
    #         split="test",
    #         split_points=dataset_split_points,
    #     )

    #     batch_size = kwargs.get('batch_size', 64)
    #     test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    #     # Load defended model based on defense type
    #     if defense_type in ('adversarial', 'embedding_at', 'inr_at'):
    #         # Load adversarially trained model
    #         if defense_checkpoint is None:
    #             at_type = 'embedding' if defense_type in ('adversarial', 'embedding_at') else 'inr'
    #             defense_checkpoint = os.path.join(
    #                 self.path_config.get_basemodel_dir(
    #                     model=self.victim_model, dataset=self.dataset_name, inr_config=self.inr_config, at_type=at_type
    #                 ),
    #                 "best.pt"
    #             )

    #         if not os.path.exists(defense_checkpoint):
    #             raise FileNotFoundError(f"Defense checkpoint not found: {defense_checkpoint}")

    #         ckpt = torch.load(defense_checkpoint, weights_only=False)

    #         # Reconstruct the model based on saved info
    #         if ckpt.get('at_type') == 'embedding' or defense_type in ('adversarial', 'embedding_at'):
    #             # Load NFT components
    #             victim_dict = load_victim_model(   
    #                 victim_model=self.victim_model,
    #                 dataset_name=self.dataset_name,
    #                 base_path=self.base_path,
    #                 device=self.device,
    #                 inr_config=self.inr_config,
    #                 path_config=self.path_config,
    #                 train_loader=test_loader,
    #                 at_type="embedding"
    #             )

    #             # Load saved weights
    #             if 'encoder' in ckpt and ckpt['encoder'] is not None:
    #                 victim_dict['nfnet'].load_state_dict(ckpt['encoder'])
    #             if 'classifier' in ckpt and ckpt['classifier'] is not None:
    #                 victim_dict['clf'].load_state_dict(ckpt['classifier'])

    #             victim_wrapper = VictimWrapper(
    #                 model_type=self.victim_model,
    #                 model_dict=victim_dict,
    #                 device=self.device
    #             )
    #         else:
    #             # INR-space AT - load victim wrapper
    #             victim_dict = load_victim_model(
    #                 victim_model=self.victim_model,
    #                 dataset_name=self.dataset_name,
    #                 base_path=self.base_path,
    #                 device=self.device,
    #                 inr_config=self.inr_config,
    #                 path_config=self.path_config,
    #                 train_loader=test_loader,
    #                 at_type="embedding"
    #             )

    #             victim_wrapper = VictimWrapper(
    #                 model_type=self.victim_model,
    #                 model_dict=victim_dict,
    #                 device=self.device
    #             )

    #             if 'victim_wrapper' in ckpt:
    #                 victim_wrapper.load_state_dict(ckpt['victim_wrapper'])

    #         defended_model = victim_wrapper.eval()

    #     elif defense_type == 'gaussian_noise':
    #         # Gaussian noise defense
    #         sigma = kwargs.get('sigma', 0.25)

    #         # Load base victim model
    #         victim_dict = load_victim_for_at(
    #             victim_model=self.victim_model,
    #             dataset_name=self.dataset_name,
    #             base_path=self.base_path,
    #             device=self.device,
    #             inr_config=self.inr_config,
    #             path_config=self.path_config,
    #             train_loader=test_loader,
    #         )

    #         victim_wrapper = VictimWrapper(
    #             model_type=self.victim_model,
    #             model_dict=victim_dict,
    #             device=self.device
    #         ).eval()

    #         defended_model = create_defended_model(
    #             model=victim_wrapper,
    #             model_type=self.victim_model,
    #             sigma=sigma,
    #         )

    #     elif defense_type == 'diffusion':
    #         # Diffusion denoising defense
    #         timestep = kwargs.get('timestep', 100)

    #         # Load base victim model
    #         victim_dict = load_victim_for_at(
    #             victim_model=self.victim_model,
    #             dataset_name=self.dataset_name,
    #             base_path=self.base_path,
    #             device=self.device,
    #             inr_config=self.inr_config,
    #             path_config=self.path_config,
    #             train_loader=test_loader,
    #         )

    #         victim_wrapper = VictimWrapper(
    #             model_type=self.victim_model,
    #             model_dict=victim_dict,
    #             device=self.device
    #         ).eval()

    #         diffusion_config = DiffusionConfig(
    #             timestep=timestep,
    #             model_path=defense_checkpoint,
    #         )

    #         defended_model = create_diffusion_defense(
    #             dataset=self.dataset_name,
    #             config=diffusion_config,
    #             classifier=victim_wrapper,
    #             mode='denoise_only',
    #         )

    #     else:
    #         raise ValueError(f"Unknown defense_type: {defense_type}")

    #     # Evaluate against attacks
    #     eps = kwargs.get('eps', DEFAULT_EPS[self.dataset_name])
    #     steps = kwargs.get('steps', 20)

    #     clean_correct, adv_correct, total = 0, 0, 0

    #     for batch in tqdm(test_loader, desc=f"Evaluating {defense_type}"):
    #         params, img, label = batch
    #         wsfeat = WeightSpaceFeatures(*params).to(self.device)
    #         label = label.to(self.device)

    #         # Clean evaluation
    #         with torch.no_grad():
    #             if defense_type == 'diffusion':
    #                 # Diffusion defense works on images
    #                 img = img.to(self.device)
    #                 clean_logits = defended_model(img, wsfeat)
    #             else:
    #                 clean_logits = defended_model(wsfeat)

    #         clean_pred = clean_logits.argmax(dim=1)
    #         clean_correct += (clean_pred == label).sum().item()

    #         # For now, we evaluate clean accuracy only
    #         # Full adversarial evaluation would require attack generation
    #         total += label.numel()

    #     clean_acc = clean_correct / max(total, 1)

    #     print(f"\n{'='*60}")
    #     print(f"Defense Evaluation Results")
    #     print(f"  Defense: {defense_type}")
    #     print(f"  Clean Accuracy: {clean_acc:.4f}")
    #     print(f"{'='*60}\n")

    #     return {
    #         "defense_type": defense_type,
    #         "clean_acc": clean_acc,
    #         "total": total,
    #         "status": "success"
    #     }

    # def _apply_at_defense_to_dict(
    #     self,
    #     victim_dict: Dict[str, Any],
    #     dataset_name: str,
    #     victim_model: str,
    # ) -> Dict[str, Any]:
    #     """Apply adversarial training defense weights to victim model dict.

    #     This is used for gaussian/transfer attacks that work with model dicts
    #     instead of VictimWrapper.

    #     Args:
    #         victim_dict: Dictionary containing model components
    #         dataset_name: Dataset name
    #         victim_model: Victim model type

    #     Returns:
    #         Updated victim_dict with AT defense weights if enabled
    #     """
    #     if not self.defense_enabled:
    #         return victim_dict

    #     if self.defense_type not in ("embedding_at", "inr_at", "adversarial"):
    #         return victim_dict

    #     # Determine AT checkpoint path
    #     at_type = 'embedding' if self.defense_type in ('adversarial', 'embedding_at') else 'inr'
    #     defense_checkpoint = self.defense_params.get("checkpoint")

    #     if defense_checkpoint is None:
    #         defense_checkpoint = os.path.join(
    #             self.path_config.get_basemodel_dir(
    #                 model=victim_model, dataset=dataset_name, inr_config=self.inr_config, at_type=at_type
    #             ),
    #             "best.pt"
    #         )

    #     if not os.path.exists(defense_checkpoint):
    #         print(f"Warning: AT defense checkpoint not found: {defense_checkpoint}")
    #         print("Running with base model (no AT defense applied)")
    #         return victim_dict

    #     print(f"Loading adversarial training defense from: {defense_checkpoint}")
    #     ckpt = torch.load(defense_checkpoint, weights_only=False, map_location=self.device)

    #     # The checkpoint contains 'victim_wrapper' state dict with keys like 'nfnet.xxx', 'clf.xxx', etc.
    #     # We need to extract each model's state by filtering by prefix
    #     if 'victim_wrapper' in ckpt:
    #         wrapper_state = ckpt['victim_wrapper']
    #         for key, model in victim_dict.items():
    #             if model is not None and hasattr(model, 'load_state_dict'):
    #                 prefix = f"{key}."
    #                 model_state = {k[len(prefix):]: v for k, v in wrapper_state.items() if k.startswith(prefix)}
    #                 if model_state:
    #                     model.load_state_dict(model_state)
    #                     print(f"  Loaded AT weights -> {key}")
    #         print(f"AT defense loaded successfully (type={at_type})")
    #     else:
    #         # Legacy format: try old keys for backward compatibility
    #         if at_type == 'embedding':
    #             if 'encoder' in ckpt and ckpt['encoder'] is not None:
    #                 if 'nfnet' in victim_dict and victim_dict['nfnet'] is not None:
    #                     victim_dict['nfnet'].load_state_dict(ckpt['encoder'])
    #                     print("  Loaded AT encoder weights -> nfnet")
    #                 elif 'encoder' in victim_dict and victim_dict['encoder'] is not None:
    #                     victim_dict['encoder'].load_state_dict(ckpt['encoder'])
    #                     print("  Loaded AT encoder weights -> encoder")
    #             if 'classifier' in ckpt and ckpt['classifier'] is not None:
    #                 if 'clf' in victim_dict and victim_dict['clf'] is not None:
    #                     victim_dict['clf'].load_state_dict(ckpt['classifier'])
    #                     print("  Loaded AT classifier weights -> clf")
    #         print(f"AT defense loaded (legacy format, type={at_type})")

    #     return victim_dict

    SURROGATE_TRAIN_FUNC = {
        "i2i-hypernet": run_train_hypernet,
        "i2i-fd": run_train_surrogate,
        "i2i-naive": run_train_surrogate,
        "i2e-fd": run_train_surrogate,
        "i2e-naive": run_train_surrogate,
        "transfer": run_train_transfer_surrogate,
    }
    DATALOADER_MAP = {
        "inr": get_SirenAdnOriginalDataset,
        "embedding": get_SirenOriginalAndEmbeddingDataset,
    }
    # ------------------------------
    # Public API
    # ------------------------------
    def run(
        self,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        kwargs["path_config"] = self.path_config
        kwargs["inr_config"] = self.inr_config
        kwargs["exp_plot_path"] = self.exp_plot_path
        kwargs["victim_model"] = self.victim_model
        kwargs["attack_type"] = self.attack_type
        kwargs["attack_space"] = self.attack_space
        kwargs["wandb_manager"] = self.wandb
        kwargs["ddp_info"] = self.ddp_info
        kwargs['defense_type'] = self.defense_type

        is_main = self.ddp_info['rank'] == 0
        basemodel_ckpt_path = self.ensure_basemodel_trained(**kwargs)

        if basemodel_ckpt_path is None:
            raise RuntimeError(
                f"Base model training failed for {self.victim_model} on {self.dataset_name}. "
                f"Cannot proceed with attack."
            )

        if "exp_ckpt_path" not in kwargs or kwargs["exp_ckpt_path"] is None:
            kwargs["exp_ckpt_path"] = self.path_config.get_attack_checkpoint_path(
                attack_type=self.attack_type,
                dataset=self.dataset_name,
                inr_params=self.inr_config,
                attack_params=kwargs,
            )

        if (self.attack_type.startswith("i2e") and "embedding_path" not in kwargs) or kwargs.get("use_precomputed_embs", False):
            kwargs["embedding_path"] = self.path_config.get_embedding_path(
                model=self.victim_model,
                dataset=self.dataset_name,
                inr_config=self.inr_config,
                latent_dim=kwargs.get("latent_dim", 256),
            )

        # load victim model and wrap with AT defense if enabled
        victim_wrapped = load_victim_model(
                                        dataset_name=self.dataset_name,
                                        device=self.device, 
                                        load_state=True, 
                                        return_wrapped=True,
                                        ckpt_path=basemodel_ckpt_path,
                                        **kwargs)
                                        
        # Apply AT defense if enabled
        # victim_wrapped = load_at_defended_victim_model(victim_wrapper=victim_wrapped) #TODO
        victim_wrapped.eval()

        kwargs["victim_wrapped"] = victim_wrapped

        # Build INR helper
        sidelen = 32 if self.dataset_name == "cifar" else 28
        c_out = 3 if self.dataset_name == "cifar" else 1
        builder = BatchedINRBuilder(
            sidelen=sidelen,
            hidden_features=self.inr_config.width,
            hidden_layers=self.inr_config.depth,
            first_omega_0=self.inr_config.scale,
            hidden_omega_0=self.inr_config.scale,
            c_out=c_out,
        )

        kwargs["builder"] = builder
        kwargs["renderer"] = get_batch_inr(self.dataset_name)[0]

        # Build dataloaders
        dataloader_kwargs = {"siren_path": self.inr_config.get_inr_path(base_path=self.base_path, dataset=self.dataset_name),
                             "siren_prefix": self.inr_config.prefix,
                             "data_path": self.path_config.data_path, 
                             "split_points": SPLIT_POINTS[self.dataset_name]}
        
        def _build_dataloader(loader_type="inr", split=["train", "val", "test"]):
            if kwargs.get("embedding_path", None) and loader_type == "embedding":
                dataloader_kwargs["embedding_path"] = kwargs["embedding_path"]
            datasets = {s: self.DATALOADER_MAP[loader_type](**dataloader_kwargs, split=s) for s in split}
            return tuple(DataLoader(dset, batch_size=kwargs.get("batch_size", 128), shuffle=s=='train', num_workers=2, drop_last=False) for s, dset in datasets.items())

        result = {}
        if kwargs.get("evaluate_classifier", False):
            if is_main: print("Evaluating classifier accuracy on clean test set")
            kwargs["dataloader"] = (None, None, _build_dataloader(loader_type="inr", split=["test"])[0])
            res = run_evaluate_classifiers(**kwargs)
            if is_main: print(f"Classifier accuracy on {self.dataset_name}: {res['cls_acc']:.4f}")
            result = result | res

        kwargs['dataloader'] = _build_dataloader(loader_type="embedding" if ("i2e" in self.attack_type) or (kwargs.get("use_precomputed_embs", False))  else "inr")

        if self.attack_space == "image":
            assert self.attack_type in ("gaussian", "transfer", "e2e", "i2i-hypernet", "i2i-fd", "i2i-naive", "i2e-fd", "i2e-naive", "inr2vec", "mlp")
            if self.attack_type == "gaussian":
                kwargs['dataloader'] = _build_dataloader(loader_type="inr", split=["test"])
                return run_image_gaussian_attack(self, basemodel_ckpt_path=basemodel_ckpt_path, **kwargs)
            
            if self.attack_type == "e2e":
                assert self.victim_model == "mwt", "e2e attack only supports MWT victim model"
                return run_end_to_end_attack(base_path=self.base_path, **kwargs)

            kwargs['surrogate'] = self.SURROGATE_TRAIN_FUNC[self.attack_type](
                dataset_name=self.dataset_name,
                type="FD" if "fd" in self.attack_type else "Naive",
                **kwargs,
            )
            if kwargs.get('attack_against_surrogate', False):
                res = run_pgd_against_surrogate(
                    dataset_name=self.dataset_name,
                    **kwargs)
                result = result | res
            else:
                res = run_pgd(
                    dataset_name=self.dataset_name,
                    **kwargs)
                result = result | res
        
                            
            self.wandb.log({
                "clean_acc": result["clean_acc"],
                "adv_acc": result["adv_acc"],
                "total": result["total"],
            })
            return result

        elif self.attack_space == "inr":
            if self.attack_type in ('gaussian', 'transfer'):
                return run_inr_perturbation_attack(self, basemodel_ckpt_path=basemodel_ckpt_path, **kwargs)
            elif self.attack_type in ("i2i-hypernet", "i2i-fd", "i2i-naive", "i2e-fd", "i2e-naive"):
                # if is_main: print(kwargs)
                return run_inr_pgd(
                                dataset_name=self.dataset_name,
                                **kwargs
                                )
            else:
                raise ValueError(f"Unsupported attack_type for inr space: {self.attack_type}")

        # Embedding-space PGD attack on NFN embeddings (NFT pipeline only).
        elif self.attack_space == "embedding":
            if self.attack_type in ("i2e-fd", "i2e-naive") and self.victim_model in ("nft", "inr2vec"):
                kwargs['dataloader'] = _build_dataloader(loader_type="embedding")
                return run_embedding_pgd(
                    dataset_name=self.dataset_name,
                    **kwargs)

            else:
                raise ValueError(f"Unsupported attack_type for embedding space: {self.attack_type}")

        else:
            raise ValueError(f"Unsupported attack_space: {self.attack_space}")

