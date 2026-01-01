# INR-Robustness

## Environment Setup

Create and activate the conda environment:

```bash
conda env create -f environment.yml
conda activate inr
```

## How to Run Experiments

### 1. Download INR Datasets

Download INRs from [here](https://drive.google.com/drive/folders/16W6gvtU9-myZ6F2W_bTHsR6QswaFzGi_?usp=sharing) and extract them to your base path. The INR path should follow this structure:

```
base_path/sirens/siren_mnist_wts/
```

### 2. Configure Base Path

Set `base_path` in your experiment config file to point to your base path.

### 3. Run Experiments

To run experiments using the suite runner:

```bash
python src/experiments/suite_runner.py --exp 1 --name dws
```

Or specify a full config path:

```bash
python src/experiments/suite_runner.py --name suites/exp2/num_inrs/dws_mnist
```
