# Algorithm
# for inr, img, label in training data
#     emb = get_embedding(inr)
#     inr_perturbed = inr + perturbation
#     img_perturbed = inr_perturbed(x,y)
#     emb_perturbed = get_embedding(inr_perturbed)
#     delta_img = img_perturbed - img
#     d = emb_perturbed - emb / alpha
#     d^ = surrogate(img, delta_img)
#     loss = ||d - d^||^2