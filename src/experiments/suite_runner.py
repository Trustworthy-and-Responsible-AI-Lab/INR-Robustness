"""
Experiment Suite Runner for systematic INR robustness experiments.

Orchestrates batches of experiments with:
- YAML-based suite configuration
- Cartesian product parameter expansion
- Progress tracking and resume capability
- Results aggregation to CSV
- WandB experiment tracking (optional)
"""

import os
import sys
import json
import argparse
import itertools
import gc
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional
from pathlib import Path
from datetime import datetime
import time

import torch

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from omegaconf import OmegaConf

from experiments.inr_config_manager import INRConfig, INRConfigManager
from experiments.results_collector import ResultsCollector
from utils.wandb_manager import WandbManager
from utils.path_config import PathConfig


@dataclass
class DefenseConfig:
    """Configuration for a defense mechanism.

    Attributes:
        name: Defense name (for logging/identification)
        type: Defense type (none, gaussian_noise, diffusion, embedding_at, full_pipeline_at)
        params: Defense-specific parameters
        applicable_models: List of models this defense applies to
        applicable_datasets: List of datasets this defense applies to (optional)
        requires_training: Whether this defense requires training
    """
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
            applicable_models=list(d.get("applicable_models", ["nft", "nfn", "scalegmn", "dws", "inr2vec"])),
            applicable_datasets=list(d.get("applicable_datasets", ["mnist", "fashion", "cifar"])),
            requires_training=d.get("requires_training", False),
        )

    def is_applicable(self, model: str, dataset: str) -> bool:
        """Check if this defense is applicable to the given model and dataset."""
        return model in self.applicable_models and dataset in self.applicable_datasets


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment.

    Attributes:
        experiment_id: Unique identifier
        suite_name: Name of experiment suite
        dataset: Dataset name (mnist, fashion, cifar)
        victim_model: Model name (nft, nfn, scalegmn, mwt)
        attack_space: Attack space (image, inr, embedding)
        attack_type: Attack type (gaussian, transfer, i2i, i2e-fd, i2e-naive, i2i-fd, i2i-surrogate)
        inr_config: INR configuration
        attack_params: Attack-specific parameters
        defense_config: Defense mechanism configuration (optional)
        base_path: Root data path
        gpu_ids: List of GPU IDs to use
    """
    experiment_id: str
    suite_name: str
    dataset: str
    victim_model: str
    attack_space: str
    attack_type: str
    inr_config: INRConfig
    attack_params: Dict[str, Any] = field(default_factory=dict)
    defense_config: Optional[DefenseConfig] = None
    base_path: str = "/mnt/data0/jayoung/INR-Robustness"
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


class ProgressTracker:
    """Track experiment progress with JSON progress files.

    Supports:
    - Marking experiments as started/completed/failed
    - Resume capability
    - Status queries
    """

    def __init__(self, progress_file: str):
        """Initialize progress tracker.

        Args:
            progress_file: Path to JSON progress file
        """
        self.progress_file = progress_file
        self.progress = self._load_progress()

    def _load_progress(self) -> Dict[str, Any]:
        """Load progress from file."""
        if os.path.exists(self.progress_file):
            with open(self.progress_file, 'r') as f:
                return json.load(f)
        return {
            "experiments": {},  # exp_id -> {status, result, timestamp}
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
        }

    def _save_progress(self):
        """Save progress to file."""
        self.progress["last_updated"] = datetime.now().isoformat()

        os.makedirs(os.path.dirname(self.progress_file), exist_ok=True)
        with open(self.progress_file, 'w') as f:
            json.dump(self.progress, f, indent=2)

    def mark_started(self, exp_id: str):
        """Mark experiment as started."""
        self.progress["experiments"][exp_id] = {
            "status": "running",
            "started_at": datetime.now().isoformat(),
            "result": None,
        }
        self._save_progress()

    def mark_completed(self, exp_id: str, result: Dict[str, Any]):
        """Mark experiment as completed with result."""
        self.progress["experiments"][exp_id] = {
            "status": "success",
            "started_at": self.progress["experiments"].get(exp_id, {}).get("started_at"),
            "completed_at": datetime.now().isoformat(),
            "result": result,
        }
        self._save_progress()

    def mark_failed(self, exp_id: str, error_msg: str):
        """Mark experiment as failed."""
        self.progress["experiments"][exp_id] = {
            "status": "failed",
            "started_at": self.progress["experiments"].get(exp_id, {}).get("started_at"),
            "failed_at": datetime.now().isoformat(),
            "error_msg": error_msg,
        }
        self._save_progress()

    def get_status(self, exp_id: str) -> Optional[str]:
        """Get status of experiment.

        Returns:
            Status string or None if not found
        """
        return self.progress["experiments"].get(exp_id, {}).get("status")

    def get_pending(self, all_exp_ids: List[str]) -> List[str]:
        """Get list of pending experiment IDs.

        Args:
            all_exp_ids: List of all experiment IDs in suite

        Returns:
            List of pending experiment IDs
        """
        pending = []
        for exp_id in all_exp_ids:
            status = self.get_status(exp_id)
            if status is None or status == "failed":
                pending.append(exp_id)
        return pending

    def get_status_counts(self) -> Dict[str, int]:
        """Get counts by status."""
        counts = {"success": 0, "failed": 0, "running": 0, "pending": 0}
        for exp_data in self.progress["experiments"].values():
            status = exp_data.get("status", "pending")
            counts[status] = counts.get(status, 0) + 1
        return counts


class ExperimentSuite:
    """Main orchestrator for experiment suites.

    Parses YAML suite configuration, generates experiment combinations,
    executes via Attacks class, and aggregates results to CSV.

    Attributes:
        wandb_manager: WandbManager for experiment tracking (optional)
    """

    def __init__(self, suite_config_path: str, output_dir: str, wandb_enabled: bool = False):
        """Initialize experiment suite.

        Args:
            suite_config_path: Path to YAML suite configuration
            output_dir: Output directory for results and checkpoints
            wandb_enabled: Whether to enable wandb logging
        """
        self.suite_config_path = suite_config_path
        self.output_dir = output_dir

        # Load suite configuration
        self.config = OmegaConf.load(suite_config_path)
        self.suite_name = self.config.get("suite_name", "unnamed_suite")

        # Setup paths
        defaults = self.config.get("defaults", {})
        self.base_path = defaults.get("base_path", ".")
        # self.gpu_ids = defaults.get("gpu_ids", [0])

        # Initialize centralized path configuration
        self.path_config = PathConfig(base_path=self.base_path)

        # Results and checkpoint paths
        results_config = self.config.get("results", {})
        csv_name = results_config.get("csv_name", f"{self.suite_name}_results.csv")
        progress_name = results_config.get("progress", f"{self.suite_name}_progress.json")

        self.results_db_path = os.path.join(output_dir, csv_name)
        self.progress_path = os.path.join(output_dir, "progress", progress_name)

        # Initialize components
        self.results_collector = ResultsCollector(self.results_db_path)
        self.progress_tracker = ProgressTracker(self.progress_path)
        self.inr_manager = INRConfigManager(self.base_path)

        # Initialize WandbManager for experiment tracking
        self.wandb_manager = WandbManager(
            enabled=wandb_enabled,
            suite_name=self.suite_name,
        )
        if wandb_enabled:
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
        inr_type = inr_config_dict.get("inr_type", "siren")

        # Check if this is an INR ablation suite
        if "inr_ablations" in self.config:
            experiments = self._generate_inr_ablation_experiments()
        elif "attack_ablations" in self.config:
            experiments = self._generate_attack_ablation_experiments()
        elif "defenses" in self.config:
            experiments = self._generate_defense_experiments()
        elif "embedding_dims" in self.config:
            experiments = self._generate_embedding_dim_ablation_experiments()
        elif "extra_aug" in self.config:
            experiments = self._generate_num_inr_ablation_experiments()
        elif inr_type == "ffn":
            experiments = self._generate_ffn_experiments()
        else:
            experiments = self._generate_standard_experiments()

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

            if attack.attack_type.startswith("i2e") and model in ["dws", "nfn", "scalegmn", "mwt"]:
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

            if attack.attack_type.startswith("i2e") and model in ["dws", "nfn", "scalegmn", "mwt"]:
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

    def _generate_num_inr_ablation_experiments(self) -> List[ExperimentConfig]:
        """Generate experiments for INR ablation studies."""
        experiments = []

        models = self.config.get("models", [])
        datasets = self.config.get("datasets", [])
        attacks = self.config.get("attacks", [])
        extra_aug = self.config.get("extra_aug", [])

        # Get default INR config
        inr_config_dict = self.config.get("inr_config", {})
        default_inr_config = INRConfig(**inr_config_dict)

        for num_aug in extra_aug:
            ablation_name = f"num_aug_{num_aug}"
            for model, dataset, attack in itertools.product(models, datasets, attacks):
                exp_id = f"{self.suite_name}_{ablation_name}_{dataset}_{model}_{attack.attack_type}_{num_aug}_{len(experiments):03d}"
                if attack.attack_type.startswith("i2e") and model in ["dws", "nfn", "scalegmn", "mwt"]:
                    continue
                if model == "mwt" and attack.attack_type not in ["gaussian", "transfer"]:
                    continue
                params = dict(attack.get("params", {}))
                params["extra_aug"] = num_aug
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
                if model not in ["nft", "inr2vec"]:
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
                    if attack.attack_type.startswith("i2e") and model in ["dws", "nfn", "scalegmn", "mwt"]:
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

                    if attack_type.startswith("i2e") and model in ["dws", "nfn", "scalegmn", "mwt"]:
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
                        # gpu_ids=self.gpu_ids,
                    )
                    experiments.append(exp)

        return experiments

    def _generate_defense_experiments(self) -> List[ExperimentConfig]:
        """Generate experiments for defense mechanism evaluation.

        Creates experiments for each (defense x model x dataset x attack) combination,
        checking applicability of defenses to specific models/datasets.
        """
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
                if attack_type.startswith("i2e") and model in ["dws", "nfn", "scalegmn", "mwt"]:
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

    def run_suite(self, resume: bool = True, dry_run: bool = False) -> Dict[str, Any]:
        """Execute all experiments in the suite.

        Args:
            resume: Whether to resume from checkpoint
            dry_run: If True, only print experiment plan without executing

        Returns:
            Summary statistics
        """
        if dry_run:
            return self._print_suite_plan()

        print(f"\n{'='*80}")
        print(f"Running Experiment Suite: {self.suite_name}")
        print(f"{'='*80}\n")

        # Get pending experiments
        all_exp_ids = [exp.experiment_id for exp in self.experiments]
        if resume:
            pending_ids = self.progress_tracker.get_pending(all_exp_ids)
            pending_experiments = [e for e in self.experiments if e.experiment_id in pending_ids]
            print(f"Resuming: {len(pending_experiments)} pending out of {len(self.experiments)} total")
        else:
            pending_experiments = self.experiments
            print(f"Starting fresh: {len(pending_experiments)} experiments")

        # Execute experiments
        results = {
            "completed": 0,
            "failed": 0,
            "skipped": 0,
        }

        for i, exp in enumerate(pending_experiments, 1):
            print(f"\n[{i}/{len(pending_experiments)}] Running: {exp.experiment_id}")
            print(f"  Dataset: {exp.dataset}, Model: {exp.victim_model}, Attack: {exp.attack_type}")
            print(f"  INR Config: {exp.inr_config}")
            if exp.defense_config is not None and exp.defense_config.type != "none":
                print(f"  Defense: {exp.defense_config.name} ({exp.defense_config.type})")

            try:
                result = self._run_single_experiment(exp)
                results["completed"] += 1
            except Exception as e:
                import traceback
                error_msg = f"{str(e)}\n{traceback.format_exc()}"
                print(f"  ERROR: {error_msg}")
                self.progress_tracker.mark_failed(exp.experiment_id, error_msg)
                results["failed"] += 1
                continue

        # Print summary
        print(f"\n{'='*80}")
        print(f"Suite Completed: {self.suite_name}")
        print(f"  Completed: {results['completed']}")
        print(f"  Failed: {results['failed']}")
        print(f"  Results saved to: {self.results_db_path}")
        print(f"{'='*80}\n")

        return results

    def _get_attack_checkpoint_path(
        self,
        attack_type: str,
        dataset: str,
        victim_model: str,
        attack_params: Dict[str, Any],
        inr_params: Optional[Dict[str, Any]] = None,
        # latent_dim: Optional[int] = None,
    ) -> str:
        """
        Generate standardized checkpoint path for an attack.

        Uses PathConfig for consistent path generation across the project.

        Args:
            attack_type: Attack type (i2i-fd, i2e-naive, etc.)
            dataset: Dataset name
            victim_model: Victim model name
            attack_params: Attack parameters (used for param-based subdirs)

        Returns:
            Path to checkpoint directory
        """
        # Build param string for subdirectory naming
        param_parts = []


        if attack_type == "i2i-hypernet":
            old_path = attack_params.get("old_path", False)
            lr = attack_params.get("lr", 5e-5)
            kl_weight = attack_params.get("kl_weight", 0.1)
            fw_weight = attack_params.get("fw_weight", 100)
            cls_weight = attack_params.get("cls_weight", 0.1)
            recon_scale_factor = attack_params.get("recon_scale_factor", 1.0)
            # FD loss parameters (optional)
            enable_fd = attack_params.get("enable_fd", False)
            lam_der = attack_params.get("lam_der", 0.0)
            alpha = attack_params.get("alpha", 0.001)

            if old_path:
                param_parts = [
                            str(lr),
                            str(kl_weight),
                            str(fw_weight),
                            str(cls_weight),
                            str(recon_scale_factor)
                            ]

            else:
                param_parts = ["lr", str(lr),
                            "kl_weight", str(kl_weight),
                            "fw_weight", str(fw_weight),
                            "cls_weight", str(cls_weight),
                            "recon_scale_factor", str(recon_scale_factor)]

                # Add FD parameters to path if enabled
                if enable_fd:
                    param_parts.extend(["enable_fd", str(enable_fd),
                                    "lam_der", str(lam_der),
                                    "alpha", str(alpha)])
                
        elif attack_type in ("i2i-fd", "i2e-fd"):
            lr = attack_params.get("lr", 5e-5)
            lam_emb = attack_params.get("lam_emb", 1.0)
            lam_inr = attack_params.get("lam_inr", 100.0)
            lam_der = attack_params.get("lam_der", 0.1 if attack_type == 'i2i-fd' else 0.001)
            lam_cls = attack_params.get("lam_cls", "")
            # lam_recon = attack_params.get("lam_recon", 0.1)
            alpha = attack_params.get("alpha", 0.0001)
            param_parts = [str(lr), str(lam_emb) if attack_type == 'i2e-fd' else str(lam_inr), str(lam_der), str(lam_cls) if attack_type == 'i2i-fd' else "", str(alpha)]

        elif attack_type in ("i2i-naive", "i2e-naive"):
            lr = attack_params.get("lr", 5e-5)
            lam_inr = attack_params.get("lam_inr", 100.0)
            lam_cls = attack_params.get("lam_cls", 0.1)
            lam_recon = attack_params.get("lam_recon", 0.1)

            param_parts = [str(lr)] if attack_type == "i2e-naive" else [str(lr), str(lam_inr), str(lam_cls)]

        # Get base checkpoint directory from PathConfig
        ckpt_dir = self.path_config.get_attack_checkpoint_dir(
            attack_type=attack_type,
            dataset=dataset,
            victim_model=victim_model,
            inr_params=inr_params,
            latent_dim=attack_params.get("latent_dim", 256),
            extra_aug=attack_params.get("extra_aug", 0),
        )

        # Append param-based subdirectory if we have params
        if param_parts:
            param_str = "_".join(param_parts)
            ckpt_dir = os.path.join(ckpt_dir, f"{dataset}_{param_str}")

        return ckpt_dir

    def _run_single_experiment(self, exp: ExperimentConfig) -> Dict[str, Any]:
        """Run a single experiment.

        Args:
            exp: Experiment configuration

        Returns:
            Result dictionary
        """
        # Mark as started
        self.progress_tracker.mark_started(exp.experiment_id)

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

            # Set INR config
            mgr.set_inr_config(exp.inr_config)

            # Set defense config if applicable
            if exp.defense_config and exp.defense_config.type != "none":
                mgr.set_defense_config({
                    "enabled": True,
                    "type": exp.defense_config.type,
                    "params": exp.defense_config.params,
                })

                # Train AT defense if required and checkpoint doesn't exist
                if exp.defense_config.requires_training and exp.defense_config.type in ("embedding_at", "full_pipeline"):
                    # Determine AT checkpoint path - include attack_type for full_pipeline AT
                    at_type = 'embedding' if exp.defense_config.type == 'embedding_at' else 'full_pipeline'
                    path_config = PathConfig(base_path=exp.base_path)
                    if at_type == 'full_pipeline':
                        # For full_pipeline AT, include attack_type in path
                        defense_checkpoint = os.path.join(
                            path_config.get_basemodel_dir(
                                model=exp.victim_model, dataset=exp.dataset, inr_config=exp.inr_config
                            ),
                            f"adversarial_{at_type}_{exp.attack_type}",
                            "best.pt"
                        )
                    else:
                        defense_checkpoint = os.path.join(
                            path_config.get_basemodel_dir(
                                model=exp.victim_model, dataset=exp.dataset, inr_config=exp.inr_config
                            ),
                            f"adversarial_{at_type}",
                            "best.pt"
                        )

                    if not os.path.exists(defense_checkpoint):
                        print(f"  Training AT defense (checkpoint not found: {defense_checkpoint})")
                        # Extract AT training params from defense config
                        at_params = dict(exp.defense_config.params)
                        # Use training config from suite if available
                        training_config = self.config.get("training", {})
                        at_params.setdefault("num_epochs", training_config.get("epochs", 100))
                        at_params.setdefault("batch_size", training_config.get("batch_size", 64))
                        at_params.setdefault("lr", training_config.get("lr", 1e-4))

                        # Train the defense
                        defense_result = mgr.train_defense(
                            defense_type=exp.defense_config.type,
                            **at_params
                        )
                        if defense_result.get("status") == "failed":
                            raise RuntimeError(f"Failed to train AT defense: {defense_result.get('error')}")
                        print(f"  AT defense training completed: {defense_result}")
                    else:
                        print(f"  Using existing AT defense checkpoint: {defense_checkpoint}")

            # Prepare attack parameters
            attack_params = dict(exp.attack_params)

            # Add exp_ckpt_path for attacks that need it (i2i, i2e-fd, i2e-naive)
            # Use PathConfig to generate standardized checkpoint paths
            attack_params["exp_ckpt_path"] = self._get_attack_checkpoint_path(
                exp.attack_type, exp.dataset, exp.victim_model, attack_params, inr_params=exp.inr_config
            )

            # if exp.attack_type == "pgd":
            #     # PGD attack: additional params
            #     epsilon = attack_params.get("eps")
            #     num_steps = attack_params.get("steps")
            #     attack_params["pgd_params"] = {
            #         "eps": epsilon,
            #         "steps": num_steps,
            #     }
            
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

            # Mark as completed
            self.progress_tracker.mark_completed(exp.experiment_id, standardized_result)

            print(f"  Clean Acc: {standardized_result.get('clean_acc', 'N/A'):.4f}, "
                  f"Adv Acc: {standardized_result.get('adv_acc', 'N/A'):.4f}")

            return standardized_result

        finally:
            # Always finish wandb run for this experiment
            # self.wandb_manager.finish_run()

            # Clean up GPU memory to prevent OOM on subsequent experiments
            if 'mgr' in locals():
                del mgr
            gc.collect()
            torch.cuda.empty_cache()

    def _print_suite_plan(self) -> Dict[str, Any]:
        """Print experiment plan without executing."""
        print(f"\n{'='*80}")
        print(f"Experiment Suite Plan: {self.suite_name}")
        print(f"{'='*80}\n")

        print(f"Total experiments: {len(self.experiments)}")
        print(f"Output directory: {self.output_dir}")
        print(f"Results CSV: {self.results_db_path}")
        print(f"Progress: {self.progress_path}")

        # Group by configuration
        by_dataset = {}
        by_model = {}
        by_attack = {}
        by_defense = {}

        for exp in self.experiments:
            by_dataset[exp.dataset] = by_dataset.get(exp.dataset, 0) + 1
            by_model[exp.victim_model] = by_model.get(exp.victim_model, 0) + 1
            by_attack[exp.attack_type] = by_attack.get(exp.attack_type, 0) + 1
            defense_name = exp.defense_config.name if exp.defense_config else "none"
            by_defense[defense_name] = by_defense.get(defense_name, 0) + 1

        print(f"\nBreakdown:")
        print(f"  Datasets: {dict(by_dataset)}")
        print(f"  Models: {dict(by_model)}")
        print(f"  Attacks: {dict(by_attack)}")
        if len(by_defense) > 1 or (len(by_defense) == 1 and "none" not in by_defense):
            print(f"  Defenses: {dict(by_defense)}")

        print(f"\n{'='*80}\n")

        return {"total": len(self.experiments)}

    def get_status(self) -> Dict[str, Any]:
        """Get current suite status."""
        all_exp_ids = [exp.experiment_id for exp in self.experiments]
        pending = self.progress_tracker.get_pending(all_exp_ids)
        status_counts = self.progress_tracker.get_status_counts()

        return {
            "suite_name": self.suite_name,
            "total": len(self.experiments),
            "pending": len(pending),
            "status_counts": status_counts,
        }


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
    parser.add_argument("--wandb", type=bool, default=False, help="Enable wandb logging for experiment tracking")
    parser.add_argument("--config_base_path", type=str, default="/root/INR-Robustness/src", help="Path to suite YAML config")

    args = parser.parse_args()
    if args.exp is None:
        config_path = f"{args.config_base_path}/experiments/configs/{args.name}.yaml"
        output_dir = f"{args.config_base_path}/exp_results/{args.name}"
    else:
        config_path = f"{args.config_base_path}/experiments/configs/suites/exp{args.exp}/exp{args.exp}_{args.name}.yaml"
        output_dir = f"{args.config_base_path}/exp_results/exp{args.exp}"
    # Create suite
    suite = ExperimentSuite(config_path, output_dir, wandb_enabled=args.wandb)

    if args.status:
        # Show status
        status = suite.get_status()
        print(f"Suite: {status['suite_name']}")
        print(f"Total: {status['total']}")
        print(f"Pending: {status['pending']}")
        print(f"Status counts: {status['status_counts']}")
    else:
        # Run suite
        suite.run_suite(resume=args.resume, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
