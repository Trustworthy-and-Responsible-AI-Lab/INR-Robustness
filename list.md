# Adversarial attacks on INR based classifier

The pipeline can perturbed at 3 different points before classification: (in the order closest to the classifier)

1. Perturbing the embedding
2. Perturbing the INR
3. Perturbing the image

We will be using PGD to perturb.

## Perturbing the embedding

* CNN and NFN doesn't generate embeddings, so this perturbation is not applicable for NFN.
* Input is not normalized because input space is not bounded
* Stepsize = 2 * Epsilon / Number of interations
* Epsilon values for L2 and Linf are same because no standard is

### MNIST

* Models: NFT
* Norms: L2, Linf
* Epsilon: 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1
* Number of iterations (in PGD): 7, 20

### CIFAR10/100

* Models: NFT
* Norms: L2, Linf
* Epsilon: 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1
* Number of iterations (in PGD): 7, 20

## Perturbing the INR

* Input is not normalized because input space is not bounded

### MNIST dataset

* Models: NFN, NFT
* Norms: L2, Linf
* Epsilon: 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1
* Number of iterations (in PGD): 7, 20

### CIFAR10/100 dataset

* Models: NFN, NFT
* Norms: L2, Linf
* Epsilon: 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1
* Number of iterations (in PGD): 7, 20

## Perturbing the image

* Found a decent github for attacks with multiple norms with comparisons. [Link](https://github.com/ndb796/PyTorch-Adversarial-Attack-Baselines-for-ImageNet-CIFAR10-MNIST)
* Using surrogate gradient, we can approximate the gradient of the INR wrt the image which is useful in calculating the gradient of the image wrt the loss for PGD.
* All images are normalized in [0,1].
* Stepsize = 2 * Epsilon / Number of interations bounded by [1/255, 1]

### MNIST Linf

* Models: CNN, NFT, NFN
* Epsilon: 0.3
* Number of iterations: 7, 20

### MNIST L2

* Models: CNN, NFT, NFN
* Epsilon: 0.25, 0.5, 0.75, 1, 2, 4, 8
* Attack: PGD
* Number of iterations: 7, 20

### CIFAR10/100 Linf

* Models: CNN, NFT, NFN
* Epsilon: 8/255
* Attack: PGD
* Number of iterations: 7, 20

### CIFAR10/100 L2

* Models: CNN, NFT, NFN
* Epsilon: 0.25, 0.5, 0.75, 1, 2, 4, 8
* Attack: PGD
* Number of iterations: 7, 20

# Testing Countermeasures against Adversarial Attacks

1. **Adversarial training**: Train the model on adversarial examples.
2. **Denoising**: Train the model on denoised adversarial examples.

## Adversarial training

* Adopting the adversarial training framework from "Towards Deep Learning Models Resistant to Adversarial Attacks" I have chosen the following parameters for adversarial training according to the paper.
* Authors of the above paper also said that performance of Linf norm trained model is more robust to l2 attacks than standard model and mentioning DBA (decision-based attack) which I didn't quite understand. Your thoughts on this would be helpful.
* L2 adversarial training needs exploration with respect to epsilon values. Could be inspired by the perturbing experiments.

### MNIST Linf training

* Models: CNN, NFT
* Epsilon: 0.3
* Number of iterations: 7

### MNIST L2 training

* Models: CNN, NFT
* Epsilon: ??
* Number of iterations: ??

### CIFAR10/100 Linf training

* Models: CNN, NFT
* Epsilon: 8/255
* Number of iterations: ??

### CIFAR10/100 L2 training

* Models: CNN, NFT
* Epsilon: ??
* Number of iterations: ??

After training we will repeat the Perturbing the Image section to see if the adversarial training has made the model more robust to adversarial attacks.

## Denoised Smoothing

* Assuming that noise level is dataset independent.
* Only for L2 norm as we don't know if this works for Linf norm.
* Normalized images to same range was used in the original paper so we can use the same parameters.

### MNIST L2

* Models: CNN, NFT
* Epsilon: 0.25, 0.5, 0.75, 1, 2, 4, 8
* Number of iterations: 7, 20
* Noise: 0.25, 0.5, 1

### CIFAR10/100 L2

* Models: CNN, NFT
* Epsilon: 0.25, 0.5, 0.75, 1, 2, 4, 8
* Number of iterations: 7, 20
* Noise: 0.25, 0.5, 1

# Notes

* Could consider dropping adversarial training for L2 attacks as we already have denoised smoothing.
* What if we combined denoised smoothing and adversarial training?
