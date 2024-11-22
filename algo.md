# Surrogate Training Algorithm

## Inputs:

* `P(x)`: Distribution of input images.
* `f(x)`: Black-box function
  * In our case it's the training process that takes in an image and generates its embedding
* `ˆf(x; ϕ)`: Surrogate model with parameters `ϕ`.
  * Input is an image
  * Output is the embedding of the image
* `Optϕ`: Optimizer for the surrogate model parameters `ϕ`
  * We will use Adam optimizer
* `P(v)`: Distribution of random vectors `v`.
  * What distribution should we use for `v`?
    * In our previous meetings, we discussed uniform distribution.
* `ϵ`: Small positive scalar for finite difference approximation.
  * What value should we use for `ϵ`?
    * This will determine the magnitude for pertubation.
    * Could we relate this somehow to our attacking epsilon?
* `S`: Stopping criterion (e.g., number of epochs or low enough loss).
  * What's a good enough surrogate model for us?

## Algorithm:

Repeat until stopping criterion S is satisfied for all images in our dataset:

We could batch this process for faster computation, unless you think otherwise.

1. Sample input image `x` from distribution `P(x)`.
2. Sample random vector `v` from distribution `P(v)`.

**Forward Computation:**

3. Compute the embedding`y = f(x)`.
4. Compute the embedding with random perturbation`y_p = f(x + ϵ * v)`.
5. Compute finite difference approximation of directional derivative:
   * `d = (y_p - y) / ϵ`
6. Compute surrogate model output (embedding):
   * `y_hat = ˆf(x; ϕ)`
7. Compute directional derivative of surrogate model:
   * `d_hat = ∇_x ˆf(x; ϕ) ⋅ v`
   * (Compute gradient of ˆf w.r.t `x` and take dot product with `v`)
8. Compute surrogate model loss:
   * `L_hat = (d - d_hat)²`

**Backward Computation:**

9. Compute gradients `∇_ϕ L_hat` via backpropagation.

**Parameter Update:**

10. Update surrogate model parameters:
    * Use optimizer `Optϕ` to update `ϕ`


## How to speed up the process? (1 epoch is 94 hours right now)

* Using less precision (minor speedup)

* (Not Implemented) Decrease total steps for INR
  * Image quality decreases at less than 2500 steps
  * Downstream model relies on 5000 step trained INRs
  * INR resolution:
    * hidden layers : 3 (32 neurons per layer)
    * 5000 steps of size 5 * 10^-5

* (Implemented) We need two INRs per image:
  * One for the original image (could use precomputed)
  * One for the perturbed image (will need to be trained)
  * If we used precomputed INRs then we half the training time

* (Not Implemented) Parallelize the inr training process for every image in the batch?

* Only train on a subset of the training data?

* (Implemented and Trained) Pretrained model for img to embedding (warm start)
  * MLP : 3 hidden layers (512 neurons per layer)
    * Maps 28x28 img to 16x256 embedding
  * Surrogate Embedding Generator Accuracy = 93.2%
  * Original Embedding Classifier Accuracy = 98.5%
  * Use this model for naive PGD attack
  * Use this model to match blackbox gradient and converge faster