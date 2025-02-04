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

## Current Status:
* Setup a script to evaluate the trasferrability of surrogate model
  * Given a surrogate model, we can evaluate the transferability of the attack

* To get a surrogate model 2 options:
  * Using the naive surrogate model (img to embedding)
    * Accuracy goes down to 40% for eps 1 (20 step attack)
    * Accuracy goes down to 93% for eps 0.3 (7 step attack at lr = 15 *  0.3 / 7)
      * for lr with constant factor = 2, 9, 20 accuracy is 97%
  * Using the surrogate model trained on gradient (still in training as model is not converging)
    * Reduced learning rate by 1/100 from 5e-5 to 5e-8 to see if it converges (in training)
    * Accumulating gradients over multiple images would make the computational graph too large (putting optimizer.step() outside the loop)
    * Current strategy:
      ```
        for epoch in epochs
          for imgs in batch
            for img in imgs
              y = get emb
              y_p = get perturbed emb

              d = y_p - y / alpha
              d_hat = get directional gradient

              loss = (d - d_hat) ** 2
              loss.backward() # this is expensive
              optimizer.step() # this is expensive
      ```
    * Alternative strategy: instead what if we accumulate the loss and then do backward and optimizer step per batch? Reduce layer size for checking if this works
      ```
        batch_loss = 0
        for epoch in epochs
          for imgs in batch
            for img in imgs
              y = get emb
              y_p = get perturbed emb

              d = y_p - y / alpha
              d_hat = get directional gradient

              loss = (d - d_hat) ** 2
              batch_loss += loss

          batch_loss.backward() # once per batch
          optimizer.step() # once per batch
      ```
      * This would reduce the number of backward and optimizer steps by a factor of batch size

* Try CNN to craft adv examples (Need to implement)

* Updates:

  * Batched INR Training
    - Efficiency Improvements: Training 4 INRs now takes 8 seconds (70% faster than before, where it took 20 seconds).  
    - Method: A batched INR class optimizes all INRs in a batch using shared optimization but maintains independent parameters for each INR.  
    - Accuracy: With 1000 steps at a learning rate of 5e-4, achieved 93.5% accuracy (higher than the author's recommended 5000 steps at 5e-5, yielding 89% accuracy).  

  * Hypernetwork INR Training with Classifier Loss
    - Classifier Loss Integration: Added frozen classifier loss to hypernetwork training.  
    - Results: After 25 epochs, the hypernetwork fails to generate INRs classified correctly downstream. Images are visually unappealing, and classifier accuracy remains poor.  
    - Challenge: The hypernetwork needs to generate classifiable INRs for adversarial attacks or surrogate model training to be viable for research.  

  * Surrogate Model Training
    - Efficiency Boost: Epoch time reduced from 100 hours to 6 hours by batching INR training and using 1000-step INRs.  
    - Next Steps: Further hyperparameter tuning is required to optimize surrogate performance.  

  * PGD with Surrogate Model
    - Implementation: PGD leverages the trained surrogate model's gradients to create adversarial examples.  
    - Outcome: No significant accuracy drop in the target classifier (baseline accuracy 98%).  
    - Insight: The issue may stem from a suboptimal surrogate model or robust target pipeline.