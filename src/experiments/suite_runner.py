"""
Experiment Suite Runner for systematic INR robustness experiments.

Orchestrates batches of experiments with:
- YAML-based suite configuration
- Cartesian product parameter expansion
- Progress tracking and resume capability
- Results aggregation to CSV
- WandB experiment tracking (optional)
"""

import warnings
warnings.filterwarnings("ignore")
import os
import sys
import json
import argparse
import itertools
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional
import time
import torch.distributed as dist

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils.config_utils import load_config
from utils.inr_config import INRConfig
from utils.path_config import PathConfig
from utils.results_collector import ResultsCollector
from utils.wandb_manager import WandbManager


@dataclass
class DefenseConfig:

    name: str = "none"
    type: str = "none"
    params: Dict[str, Any] = field(default_factory=dict)
    applicable_models: List[str] = field(default_factory=lambda: ["nft", "nfn", "scalegmn", "dws"])
    applicable_datasets: List[str] = field(default_factory=lambda: ["mnist", "fashion", "cifar"])
    requires_training: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "type": self.type,
            "params": self.params,
            "applicable_models": self.applicable_models,
            "applicable_datasets": self.applicable_datasets,
            "requires_training": self.requires_training,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DefenseConfig":
        """Create from dictionary."""
        return cls(
            name=d.get("name", "none"),
            type=d.get("type", "none"),
            params=dict(d.get("params", {})),
            applicable_models=list(d.get("applicable_models", ["nft", "nfn", "scalegmn", "dws"])),
            applicable_datasets=list(d.get("applicable_datasets", ["mnist", "fashion", "cifar"])),
            requires_training=d.get("requires_training", False),
        )

    def is_applicable(self, model: str, dataset: str) -> bool:
        """Check if this defense is applicable to the given model and dataset."""
        return model in self.applicable_models and dataset in self.applicable_datasets


@dataclass
class ExperimentConfig:
    experiment_id: str
    suite_name: str
    dataset: str
    victim_model: str
    attack_space: str
    attack_type: str
    inr_config: INRConfig
    attack_params: Dict[str, Any] = field(default_factory=dict)
    defense_config: Optional[DefenseConfig] = None
    base_path: str = None
    # gpu_ids: List[int] = field(default_factory=lambda: [0])

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        d = asdict(self)
        # Convert INRConfig to dict
        d['inr_config'] = self.inr_config.to_dict()
        # Convert DefenseConfig to dict if present
        if self.defense_config is not None:
            d['defense_config'] = self.defense_config.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        """Create from dictionary."""
        d_copy = d.copy()
        # Convert inr_config from dict
        d_copy['inr_config'] = INRConfig.from_dict(d['inr_config'])
        # Convert defense_config from dict if present
        if d.get('defense_config') is not None:
            d_copy['defense_config'] = DefenseConfig.from_dict(d['defense_config'])
        return cls(**d_copy)


class ExperimentSuite:

    def __init__(self, suite_config_path: str, output_dir: str, wandb_enabled: bool = False,
                 base_path_override: Optional[str] = None, use_ddp=False):
        
        self.suite_config_path = suite_config_path
        self.output_dir = output_dir
        self.use_ddp = use_ddp
        self.rank = dist.get_rank() if use_ddp else 0
        self.world_size = dist.get_world_size() if use_ddp else 1
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0)) if use_ddp else 0
        self.is_main = self.rank == 0

        # Load suite configuration
        self.config = load_config(suite_config_path)
        self.suite_name = self.config.get("suite_name", "unnamed_suite")

        # Setup paths: CLI override takes precedence over YAML defaults
        defaults = self.config.get("defaults", {})
        self.base_path = base_path_override if base_path_override is not None else defaults.get("base_path", ".")
        if self.is_main: print(defaults, base_path_override)

        # Initialize centralized path configuration
        self.path_config = PathConfig(base_path=self.base_path)

        # Results and checkpoint paths
        results_config = self.config.get("results", {})
        csv_name = results_config.get("csv_name", f"{self.suite_name}_results.csv")
        # progress_name = results_config.get("progress", f"{self.suite_name}_progress.json")

        self.results_db_path = os.path.join(output_dir, csv_name)
        # self.progress_path = os.path.join(output_dir, "progress", progress_name)

        # Initialize components
        self.results_collector = ResultsCollector(self.results_db_path)

        # Initialize WandbManager for experiment tracking
        self.wandb_manager = WandbManager(
            enabled=wandb_enabled,
            suite_name=self.suite_name,
        )
        if wandb_enabled and self.is_main:
            print(f"[WandB] Experiment tracking enabled for suite '{self.suite_name}'")

        # Generate experiments
        self.experiments = self.generate_experiments()

    def generate_experiments(self) -> List[ExperimentConfig]:
        """Generate all experiment combinations from suite config.

        Returns:
            List of ExperimentConfig objects
        """
        experiments = []

        # Check INR type from config (default to siren)
        inr_config_dict = self.config.get("inr_config", {})

        # Check if this is an INR ablation suite
        if "inr_ablations" in self.config:
            experiments = self._generate_inr_ablation_experiments()
        elif "attack_ablations" in self.config:
            experiments = self._generate_attack_ablation_experiments()
        elif "defenses" in self.config:
            experiments = self._generate_defense_experiments()
        elif "embedding_dims" in self.config:
            experiments = self._generate_embedding_dim_ablation_experiments()
        else:
            experiments = self._generate_standard_experiments()


        if self.is_main:
            print(f"Generated {len(experiments)} experiments for suite '{self.suite_name}'")
        return experiments

    def _generate_standard_experiments(self) -> List[ExperimentConfig]:
        """Generate experiments from standard Cartesian product."""
        experiments = []

        models = self.config.get("models", [])
        datasets = self.config.get("datasets", [])
        attacks = self.config.get("attacks", [])

        # Get default INR config
        inr_config_dict = self.config.get("inr_config", {})
        default_inr_config = INRConfig(**inr_config_dict)

        # Cartesian product: models × datasets × attacks
        for model, dataset, attack in itertools.product(models, datasets, attacks):
            exp_id = f"{self.suite_name}_{dataset}_{model}_{attack.attack_type}_{len(experiments):03d}"

            if attack.attack_type.startswith("i2e") and model.split("_")[0] in ["dws", "nfn", "scalegmn", "mwt"]:
                continue
            if model == "mwt" and attack.attack_type not in ["gaussian", "transfer"]:
                continue

            exp = ExperimentConfig(
                experiment_id=exp_id,
                suite_name=self.suite_name,
                dataset=dataset,
                victim_model=model,
                attack_space=attack.attack_space,
                attack_type=attack.attack_type,
                inr_config=default_inr_config,
                attack_params=dict(attack.get("params", {})),
                base_path=self.base_path,
                # gpu_ids=self.gpu_ids,
            )
            experiments.append(exp)

        return experiments

    def _generate_ffn_experiments(self) -> List[ExperimentConfig]:
        """Generate experiments for FFN (Fourier Feature Networks).

        FFN experiments use a different INR representation with path:
        {base_path}/raw/ffns/{dataset_name}/ffn_{label}s
        """
        experiments = []

        models = self.config.get("models", [])
        datasets = self.config.get("datasets", [])
        attacks = self.config.get("attacks", [])

        # Create FFN INR config
        ffn_inr_config = INRConfig(inr_type="ffn")

        # Cartesian product: models × datasets × attacks
        for model, dataset, attack in itertools.product(models, datasets, attacks):
            exp_id = f"{self.suite_name}_{dataset}_{model}_{attack.attack_type}_{len(experiments):03d}"

            if attack.attack_type.startswith("i2e") and model.split("_")[0] in ["dws", "nfn", "scalegmn", "mwt"]:
                continue
            if model == "mwt" and attack.attack_type not in ["gaussian", "transfer"]:
                continue

            exp = ExperimentConfig(
                experiment_id=exp_id,
                suite_name=self.suite_name,
                dataset=dataset,
                victim_model=model,
                attack_space=attack.attack_space,
                attack_type=attack.attack_type,
                inr_config=ffn_inr_config,
                attack_params=dict(attack.get("params", {})),
                base_path=self.base_path,
            )
            experiments.append(exp)

        return experiments
    
    def _generate_embedding_dim_ablation_experiments(self) -> List[ExperimentConfig]:
        """Generate experiments for INR ablation studies."""
        experiments = []

        models = self.config.get("models", [])
        datasets = self.config.get("datasets", [])
        attacks = self.config.get("attacks", [])
        embedding_dims = self.config.get("embedding_dims", [])

        # Get default INR config
        inr_config_dict = self.config.get("inr_config", {})
        default_inr_config = INRConfig(**inr_config_dict)

        for embedding_dim in embedding_dims:
            ablation_name = f"embed_dim_{embedding_dim}"
            for model, dataset, attack in itertools.product(models, datasets, attacks):
                exp_id = f"{self.suite_name}_{ablation_name}_{dataset}_{model}_{attack.attack_type}_{embedding_dim}_{len(experiments):03d}"
                if model.split("_")[0] not in ["nft", "inr2vec"]:
                    continue
                params = dict(attack.get("params", {}))
                params["latent_dim"] = embedding_dim
                exp = ExperimentConfig(
                    experiment_id=exp_id,
                    suite_name=self.suite_name,
                    dataset=dataset,
                    victim_model=model,
                    attack_space=attack.attack_space,
                    attack_type=attack.attack_type,
                    inr_config=default_inr_config,
                    attack_params=params,
                    base_path=self.base_path,
                    # gpu_ids=self.gpu_ids,
                )
                experiments.append(exp)

        return experiments
    
    def _generate_inr_ablation_experiments(self) -> List[ExperimentConfig]:
        """Generate experiments for INR ablation studies."""
        experiments = []

        models = self.config.get("models", [])
        datasets = self.config.get("datasets", [])
        attacks = self.config.get("attacks", [])
        inr_ablations = self.config.get("inr_ablations", [])

        # For each ablation group
        for ablation in inr_ablations:
            ablation_name = ablation.get("name", "unnamed")
            configs = ablation.get("configs", [])

            # For each INR config in ablation
            for inr_cfg_dict in configs:
                inr_config = INRConfig(**inr_cfg_dict)

                # Generate experiments for this INR config
                for model, dataset, attack in itertools.product(models, datasets, attacks):
                    exp_id = f"{self.suite_name}_{ablation_name}_{dataset}_{model}_{attack.attack_type}_{inr_config}_{len(experiments):03d}"
                    if attack.attack_type.startswith("i2e") and model.split("_")[0] in ["dws", "nfn", "scalegmn", "mwt"]:
                        continue
                    if model == "mwt" and attack.attack_type not in ["gaussian", "transfer"]:
                        continue
                    exp = ExperimentConfig(
                        experiment_id=exp_id,
                        suite_name=self.suite_name,
                        dataset=dataset,
                        victim_model=model,
                        attack_space=attack.attack_space,
                        attack_type=attack.attack_type,
                        inr_config=inr_config,
                        attack_params=dict(attack.get("params", {})),
                        base_path=self.base_path,
                        # gpu_ids=self.gpu_ids,
                    )
                    experiments.append(exp)

        return experiments

    def _generate_attack_ablation_experiments(self) -> List[ExperimentConfig]:
        """Generate experiments for attack parameter ablation studies."""
        experiments = []

        models = self.config.get("models", [])
        datasets = self.config.get("datasets", [])
        attack_ablations = self.config.get("attack_ablations", [])

        # Default INR config
        inr_config_dict = self.config.get("inr_config", {})
        default_inr_config = INRConfig(**inr_config_dict)

        # For each attack ablation
        for ablation in attack_ablations:
            ablation_name = ablation.get("name", "unnamed")
            attack_space = ablation.get("attack_space")
            attack_type = ablation.get("attack_type")
            param_sweep = ablation.get("param_sweep", {})

            # Generate Cartesian product of parameter sweep
            param_names = list(param_sweep.keys())
            param_values = [param_sweep[name] for name in param_names]

            for model, dataset in itertools.product(models, datasets):
                for param_combo in itertools.product(*param_values):
                    # Create attack params dict
                    attack_params = dict(zip(param_names, param_combo))

                    exp_id = f"{self.suite_name}_{ablation_name}_{dataset}_{model}_{len(experiments):03d}"

                    if attack_type.startswith("i2e") and model.split("_")[0] in ["dws", "nfn", "scalegmn", "mwt"]:
                        continue
                    if model == "mwt" and attack_type not in ["gaussian", "transfer"]:
                        continue

                    exp = ExperimentConfig(
                        experiment_id=exp_id,
                        suite_name=self.suite_name,
                        dataset=dataset,
                        victim_model=model,
                        attack_space=attack_space,
                        attack_type=attack_type,
                        inr_config=default_inr_config,
                        attack_params=attack_params,
                        base_path=self.base_path,
                    )
                    experiments.append(exp)

        return experiments

    def _generate_defense_experiments(self) -> List[ExperimentConfig]:

        experiments = []

        models = self.config.get("models", [])
        datasets = self.config.get("datasets", [])
        attacks = self.config.get("attacks", [])
        defenses = self.config.get("defenses", [])

        # Default INR config
        inr_config_dict = self.config.get("inr_config", {})
        default_inr_config = INRConfig(**inr_config_dict)

        # For each defense configuration
        for defense_dict in defenses:
            defense_name = defense_dict.get("name", "unnamed")
            defense_type = defense_dict.get("type", "none")
            defense_params = dict(defense_dict.get("params", {}))
            applicable_models = defense_dict.get("applicable_models", models)
            applicable_datasets = defense_dict.get("applicable_datasets", datasets)
            requires_training = defense_dict.get("requires_training", False)

            # Create DefenseConfig
            defense_config = DefenseConfig(
                name=defense_name,
                type=defense_type,
                params=defense_params,
                applicable_models=applicable_models,
                applicable_datasets=applicable_datasets,
                requires_training=requires_training,
            )

            # Generate experiments for this defense x models x datasets x attacks
            for model, dataset, attack in itertools.product(models, datasets, attacks):
                # Skip if defense not applicable to this model/dataset
                if not defense_config.is_applicable(model, dataset):
                    continue

                attack_space = attack.get("attack_space", "image")
                attack_type = attack.get("attack_type", "gaussian")
                attack_params = dict(attack.get("params", {}))

                # Skip invalid model/attack combinations
                if attack_type.startswith("i2e") and model.split("_")[0] in ["dws", "nfn", "scalegmn", "mwt"]:
                    continue
                if model == "mwt" and attack_type not in ["gaussian", "transfer"]:
                    continue

                exp_id = f"{self.suite_name}_{defense_name}_{dataset}_{model}_{attack_type}_{len(experiments):03d}"

                exp = ExperimentConfig(
                    experiment_id=exp_id,
                    suite_name=self.suite_name,
                    dataset=dataset,
                    victim_model=model,
                    attack_space=attack_space,
                    attack_type=attack_type,
                    inr_config=default_inr_config,
                    attack_params=attack_params,
                    defense_config=defense_config,
                    base_path=self.base_path,
                )
                experiments.append(exp)

        return experiments

    def run_suite(self) -> Dict[str, Any]:
        if self.is_main: 
            print(f"\n{'='*80}")
            print(f"Running Experiment Suite: {self.suite_name}")
            print(f"{'='*80}\n")

        # Execute experiments
        results = {
            "completed": 0,
            "failed": 0,
            "skipped": 0,
        }

        for i, exp in enumerate(self.experiments, 1):
            if self.is_main: 
                print(f"\n[{i}/{len(self.experiments)}] Running: {exp.experiment_id}")
                print(f"  Dataset: {exp.dataset}, Model: {exp.victim_model}, Attack: {exp.attack_type}")
                print(f"  INR Config: {exp.inr_config}")
            if exp.defense_config is not None and exp.defense_config.type != "none":
                if self.is_main:  print(f"  Defense: {exp.defense_config.name} ({exp.defense_config.type})")

            try:
                result = self._run_single_experiment(exp)
                results["completed"] += 1
            except Exception as e:
                import traceback
                error_msg = f"{str(e)}\n{traceback.format_exc()}"
                if self.is_main: print(f"  ERROR: {error_msg}")
                results["failed"] += 1
                continue

        # Print summary
        if self.is_main:
            print(f"\n{'='*80}")
            print(f"Suite Completed: {self.suite_name}")
            print(f"  Completed: {results['completed']}")
            print(f"  Failed: {results['failed']}")
            print(f"  Results saved to: {self.results_db_path}")
            print(f"{'='*80}\n")

        return results

    def _run_single_experiment(self, exp: ExperimentConfig) -> Dict[str, Any]:
        # Initialize wandb run for this experiment
        defense_name = exp.defense_config.name if exp.defense_config else "none"
        run_name = self.wandb_manager.generate_run_name(
            dataset=exp.dataset,
            model=exp.victim_model,
            attack_type=exp.attack_type,
        )
        if defense_name != "none":
            run_name = f"{run_name}_{defense_name}"

        tags = self.wandb_manager.generate_tags(
            dataset=exp.dataset,
            model=exp.victim_model,
            attack_space=exp.attack_space,
            attack_type=exp.attack_type,
        )
        # Add defense tag if applicable
        if exp.defense_config and exp.defense_config.type != "none":
            tags.append(f"defense:{exp.defense_config.type}")

        self.wandb_manager.init_run(
            name=run_name,
            group=self.suite_name,
            tags=tags,
            config=exp.to_dict(),
            job_type="attack",
        )

        try:
            # Import Attacks class (lazy import to avoid circular dependencies)
            # sys.path.insert(0, os.path.join(self.base_path, "src"))
            from attacks.run_attacks import Attacks

            # Create Attacks instance
            start_time = time.time()

            mgr = Attacks(
                attack_space=exp.attack_space,
                attack_type=exp.attack_type,
                dataset_name=exp.dataset,
                victim_model=exp.victim_model,
                base_path=exp.base_path,
                wandb_manager=self.wandb_manager,  # Pass wandb manager
            )
    
            # DDP info 전달
            mgr.ddp_info = {
                "use_ddp": self.use_ddp,
                "rank": self.rank,
                "world_size": self.world_size,
                "local_rank": self.local_rank,
            }
            

            # Set INR config
            mgr.inr_config = exp.inr_config

            # Set defense config if applicable
            if exp.defense_config and exp.defense_config.type != "none":
                mgr.set_defense_config({
                    "enabled": True,
                    "type": exp.defense_config.type,
                    "params": exp.defense_config.params,
                })

            # Prepare attack parameters
            attack_params = dict(exp.attack_params)

            # Add exp_ckpt_path for attacks that need it (i2i, i2e-fd, i2e-naive)
            # Use PathConfig to generate standardized checkpoint paths
            attack_params["exp_ckpt_path"] = self.path_config.get_attack_checkpoint_path(
                exp.attack_type, 
                exp.dataset, 
                exp.victim_model, 
                attack_params, 
                inr_params=exp.inr_config
            )
            
            # Run attack
            result = mgr.run(**attack_params)
            training_time = time.time() - start_time

            # Standardize result format
            standardized_result = mgr.get_result_dict(result)
            standardized_result["training_time_sec"] = training_time
            standardized_result["status"] = "success"

            # Add defense info to result if applicable
            if exp.defense_config and exp.defense_config.type != "none":
                standardized_result["defense_name"] = exp.defense_config.name
                standardized_result["defense_type"] = exp.defense_config.type
                standardized_result["defense_params"] = exp.defense_config.params

            # Log summary to wandb
            wandb_summary = {
                "final/clean_acc": standardized_result.get("clean_acc"),
                "final/adv_acc": standardized_result.get("adv_acc"),
                "final/total_samples": standardized_result.get("total"),
                "final/training_time_sec": training_time,
            }
            if exp.defense_config and exp.defense_config.type != "none":
                wandb_summary["final/defense"] = exp.defense_config.name
            self.wandb_manager.log_summary(wandb_summary)

            # Save to CSV
            self.results_collector.append_result(
                exp_config=exp.to_dict(),
                attack_result=standardized_result
            )
            if self.is_main:  print(f"Suite result: {standardized_result}")
            # print(f"  Clean Acc: {standardized_result.get('clean_acc', 'N/A'):.4f}, "
            #       f"Adv Acc: {standardized_result.get('adv_acc', 'N/A'):.4f}")

            return standardized_result

        finally:
            self.wandb_manager.finish_run()


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Run experiment suite")
    # parser.add_argument("--config", required=True, help="Path to suite YAML config")
    parser.add_argument("--exp", help="Path to suite YAML config")
    parser.add_argument("--name", default="i2i-fd", help="Path to suite YAML config")
    # parser.add_argument("--output-dir", default="src/results", help="Output directory")
    parser.add_argument("--resume", action="store_true", default=False, help="Resume from checkpoint")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Start fresh")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without executing")
    parser.add_argument("--status", action="store_true", help="Show suite status")
    parser.add_argument("--wandb", action="store_true", help="Enable wandb logging for experiment tracking")
    parser.add_argument("--config_base_path", type=str,
                        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        help="Base path to the src/ directory")

    args = parser.parse_args()
    if args.exp is None:
        config_path = f"{args.config_base_path}/experiments/configs/{args.name}.yaml"
        output_dir = f"{args.config_base_path}/exp_results/{args.name}"
    else:
        config_path = f"{args.config_base_path}/experiments/configs/suites/exp{args.exp}/exp{args.exp}_{args.name}.yaml"
        output_dir = f"{args.config_base_path}/exp_results/exp{args.exp}"

    # Derive project root from config_base_path (src/ → parent dir)
    # base_path_override = os.path.dirname(args.config_base_path)
    # DDP setup if launched with torchrun
    use_ddp = int(os.environ.get("WORLD_SIZE", 1)) > 1
    rank = 0
    if use_ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        import torch
        torch.cuda.set_device(local_rank)

    suite = ExperimentSuite(config_path, output_dir, wandb_enabled=args.wandb and rank == 0, use_ddp=use_ddp)
                            # base_path_override=base_path_override)
    suite.run_suite()


if __name__ == "__main__":
    main()
