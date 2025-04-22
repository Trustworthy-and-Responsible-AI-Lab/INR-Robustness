## Task List
- [x] Train a naive surrogate (match img to emb) for MNIST
    - Accuracy drop to 33% for eps 0.6
- [x] Train a real surrogate (match directional derivatives) (perturbing imgs) for MNIST
    - Accuracy drop to 50% for eps 0.6
- [x] Train a real surrogate (match directional derivatives) (perturbing inrs) for MNIST
    - Accuracy drop to 50% for eps 0.6
- [x] Train a modified real surrogate (combining matching emb loss, clf loss, directional derivatives for MNIST)
    - Accuracy drop to 10%-20% for eps 0.6 using BPDA (Best)
  
- [x] Train a naive surrogate (match img to emb) for FashionMNIST (baseline accuracy ~ 79%)
    - Accuracy drop to 17% for eps 0.6 using BPDA
- [ ] Train a modified real surrogate (combining matching emb loss, clf loss, directional derivatives for FashionMNIST)
  
- [ ] Train a naive surrogate (match img to emb) for CIFAR-10
- [ ] Train a real surrogate (combining matching emb loss, clf loss, directional derivatives for FashionMNIST) for CIFAR-10

- [x] Implement BPDA attack framework for different forward pass and backward pass (Strongest adversary)

- [ ] (In progress) Implement denoiser defense for MNIST and test robustness
  - [ ] Train unconditional diffusion model for MNIST
  - [ ] Modify the smooth denoiser code to for robust MNIST model
- [ ] (In progress) Implement denoiser defense for FashionMNIST and test robustness
  -  Train unconditional diffusion model for FashionMNIST
- [x] Implement denoiser defense for CIFAR-10 and test robustness
  - [x] Train unconditional diffusion model for CIFAR-10

- [ ] Implement adversarial training for MNIST (will require retraining of the NFT models)
- [ ] Implement adversarial training for CIFAR-10 (will require retraining of the NFT models)

## Experiment Timeline (Abstract submission 15 May 2025)

| Week | Task |
|------|------|
| 2/12 - 2/19 | Train a naive surrogate (match img to emb) for MNIST, Train a real surrogate (match directional derivatives) (perturbing inrs) for MNIST |
| 2/19 - 2/26 | Train a naive surrogate (match img to emb) for FashionMNIST |
| 2/26 - 3/5 | Train a real surrogate (match directional derivatives) for FashionMNIST |
| 3/5 - 3/12 | Train a naive surrogate (match img to emb) for CIFAR-10, Train a real surrogate (combining matching emb loss, clf loss, directional derivatives for CIFAR-10) |
| 3/12 - 3/19 | Implement denoiser defense for MNIST and test robustness |
| 3/19 - 3/26 | Implement denoiser defense for FashionMNIST and test robustness |
| 3/26 - 4/2 | Implement denoiser defense for CIFAR-10 and test robustness |
| 4/2 - 4/9 | Split workload and run experiments from the list.md document |
| 4/9 - 4/16 | Split workload and run experiments from the list.md document |
| 4/16 - 4/23 | Compile experiment results into tables |
| 4/23 - 4/30 | Run additional experiments if needed |
| 4/30 - 5/7 | |
| 5/7 - 5/14 | |
