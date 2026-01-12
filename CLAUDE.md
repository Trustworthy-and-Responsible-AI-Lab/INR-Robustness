# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research project studying adversarial robustness of Implicit Neural Representation (INR)-based classifiers. These classifiers operate on INR weights/parameters rather than raw images, enabling novel attack vectors and defense mechanisms across multiple representation spaces.

## Environment Setup

```bash
conda env create -f environment.yml
conda activate inr
```

## Running Experiments

```bash
# Basic experiment run
python src/experiments/suite_runner.py --exp 1 --name dws

# With full config path
python src/experiments/suite_runner.py --name suites/exp2/num_inrs/dws_mnist

# Batch execution with GPU selection
bash src/experiments/run.sh <GPU_ID> <EXP_NUM> <EXP_NAME>
```

INR datasets must be downloaded from Google Drive (see readme.md) and `base_path` set in experiment configs.

## Architecture

### Code Organization

- **src/basemodels/**: Weight-space classifiers (DWS, NFN, NFT, ScaleGMN, MWT) + INR2Vec embeddings
- **src/attacks/**: Attack implementations across spaces (Gaussian, Transfer, I2I, I2E, Hypernet, PGD)
- **src/defences/**: Defense mechanisms (Gaussian noise smoothing, adversarial training, diffusion denoising)
- **src/experiments/**: Experiment orchestration (suite_runner.py, config management, results collection)
- **src/inr/**: SIREN-based INR generation utilities
- **src/utils/**: Shared utilities (path config, WandB manager, config helpers)

### Experiment Flow

```
suite_runner.py → ExperimentConfig + DefenseConfig → Model Training + Attack + Defense → ResultsCollector → WandB
```

### Attack Spaces

- **Image space**: Gaussian perturbation, Transfer attacks (ResNet surrogate)
- **Weight space**: I2I (INR-to-INR) attacks using PGD, hypernetworks, finite differences
- **Embedding space**: I2E (INR-to-Embedding) attacks via surrogate models

### Model-Attack Compatibility

| Model | Gaussian | Transfer | I2I | I2E |
|-------|----------|----------|-----|-----|
| DWS | ✓ | ✓ | ✓ | ✗ |
| NFN | ✓ | ✓ | ✓ | ✗ |
| NFT | ✓ | ✓ | ✓ | ✓ |
| ScaleGMN | ✓ | ✓ | ✓ | ✗ |
| MWT | ✓ | ✓ | ✗ | ✗ |

### Configuration System

- YAML-based experiment suites in `src/experiments/configs/`
- Model configs in `src/basemodels/configs/`
- Custom DictConfig wrapper (not Hydra/OmegaConf runtime)
- Supports Cartesian product parameter expansion for ablations
- INR variations: depth {0,1,3}, width {16,32,64}, scale {10,30,60}, augment_count {1,5,10,20}

### Key Dependencies

- PyTorch + CUDA 12.1
- torch_geometric (graph operations)
- perceiver_pytorch (perceiver architecture)
- einops (tensor manipulation)
- wandb (experiment tracking)
