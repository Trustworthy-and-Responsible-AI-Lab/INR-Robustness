## Task List
- [x] Train a naive surrogate (match img to emb) for MNIST
    - Accuracy drop to 33% for eps 0.6
- [x] Train a real surrogate (match directional derivatives) (perturbing imgs) for MNIST
    - Accuracy drop to 50% for eps 0.6
- [x] Train a real surrogate (match directional derivatives) (perturbing inrs) for MNIST
    - Accuracy drop to 50% for eps 0.6
- [ ] Train a naive surrogate (match img to emb) for CIFAR-10
    - ??
- [ ] Train a real surrogate (match directional derivatives) (method unknown) for CIFAR-10
    - ??

- [ ] Implement denoiser defense for MNIST and test robustness
- [ ] Implement denoiser defense for CIFAR-10 and test robustness

### May not be necessary depending on if denoiser defense is robust

- [ ] Implement adversarial training for MNIST (will require retraining of the NFT models)
- [ ] Implement adversarial training for CIFAR-10 (will require retraining of the NFT models)

## Experiment Timeline (Abstract submission 15 May 2025)

| Week | Task |
|------|------|
| 2/12 - 2/19 | Train a naive surrogate (match img to emb) for MNIST, Train a real surrogate (match directional derivatives) (perturbing inrs) for MNIST |
| 2/19 - 2/26 | Train a naive surrogate (match img to emb) for CIFAR-10 |
| 2/26 - 3/5 | Train a real surrogate (match directional derivatives) (method unknown) for CIFAR-10 |
| 3/5 - 3/12 | Implement denoiser defense for MNIST and test robustness |
| 3/12 - 3/19 | Implement denoiser defense for CIFAR-10 and test robustness |
| 3/19 - 3/26 | Split workload and run experiments from the list.md document |
| 3/26 - 4/2 | Split workload and run experiments from the list.md document |
| 4/2 - 4/9 | Compile experiment results into tables |
| 4/9 - 4/16 | Run additional experiments if needed |
| 4/16 - 4/23 | |
| 4/23 - 4/30 | |
| 4/30 - 5/7 | |
| 5/7 - 5/14 | |
