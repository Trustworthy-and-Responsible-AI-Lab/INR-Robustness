# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

INR-Robustness is a research framework for studying adversarial robustness of Implicit Neural Representation (INR) based classifiers. It implements multiple attacks (image-space, INR-space, embedding-space) and defenses on models trained on SIREN representations.

## Environment Setup

```bash
conda env create -f environment.yml
conda activate inr
```

Requires pre-downloaded SIREN weights from Google Drive - see readme.md for link.

## Running Experiments

Primary entry point via suite runner:

```bash
# Run experiment suite by experiment number and model name
python src/experiments/suite_runner.py --exp 1 --name dws

# Or specify a full config path
python src/experiments/suite_runner.py --name suites/exp2/num_inrs/dws_mnist
```

Experiment configs are in `src/experiments/configs/suites/`.

## Architecture

### Core Modules (under `src/`)

- **`attacks/`** - Attack implementations
  - `run_attacks.py` - Core orchestrator with `Attacks` class and `train_*` functions for each model type
  - `gaussian_perturb/`, `transfer/`, `hypernet/`, `surrogate/` - Attack-specific implementations
  - `torchattacks/` - PGD and related attack implementations

- **`basemodels/`** - Model implementations (NFT, NFN, DWS, ScaleGMN, MWT, INR2Vec)
  - Each model has a corresponding `train_*` function in `run_attacks.py`
  - Model configs in `basemodels/configs/`
  - `inr2vec/` is a sub-package from a separate ICLR 2023 paper

- **`defences/`** - Defense mechanisms
  - Gaussian noise (`gaussian_noise.py`), diffusion denoising (`diffusion_denoiser.py`), adversarial training (`adversarial_training.py`)
  - `improved-diffusion/` subpackage for diffusion models

- **`experiments/`** - Experiment orchestration
  - `suite_runner.py` - Main entry point, loads YAML configs and runs experiment matrix
  - `inr_config_manager.py` - Manages INR hyperparameter ablations (depth, width, scale, augment_count)
  - `results_collector.py` - Aggregates results to CSV

- **`utils/`** - Global utilities
  - `path_config.py` - Centralized path management for data, models, checkpoints
  - `wandb_manager.py` - Weights & Biases integration
  - `config_utils.py` - Custom `DictConfig` class (dict + attribute access)

### Execution Flow

```
suite_runner.py
  └─ ExperimentSuite (loads YAML, generates experiment matrix via Cartesian product)
      ├─ For each (model, dataset, attack) combination:
      │   ├─ Train victim model using train_* functions from run_attacks.py
      │   ├─ Apply defense if configured
      │   └─ Execute attack via Attacks class
      └─ Save results to CSV, track progress in JSON
```

### Attack Types

- **Image-space:** `gaussian` (noise perturbation), `transfer` (from standard models)
- **INR-space:** `i2i-naive`, `i2i-fd` (feature derivative), `i2i-hyper` (hypernetwork-based)
- **Embedding-space:** `i2e-naive`, `i2e-fd`

### Path Structure

Managed by `PathConfig` in `utils/path_config.py`:
```
{base_path}/
├── sirens/siren_{dataset}_wts/           # Pre-trained SIREN weights
├── attacks/checkpoints/                   # Attack model checkpoints
├── basemodels/{model}/{dataset}/          # Trained classifiers
└── raw/                                   # Raw datasets
```

## Configuration

Experiments are configured via YAML files with:
- `models`, `datasets`, `attacks` lists for Cartesian product experiment matrix
- `inr_config` for SIREN hyperparameters (depth, width, scale, augment_count)
- `execution` settings for parallelism and resumption
- `defaults.base_path` must point to your data directory

## Key Patterns

- **Config-driven experiments:** All parameters in YAML, no hardcoding
- **Resumable execution:** Progress tracked in JSON files
- **Model training:** Add new models by implementing `train_*` function in `run_attacks.py`
- **Attack routing:** `Attacks` class routes to appropriate implementation based on `attack_type` and `attack_space`
