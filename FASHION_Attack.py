from experiments.classify_inr2array import TransformerClassifier, load_data, make_dataset
from experiments.inr2array import AutoEncoder
from experiments.siren_utils import unprocess_img_arr

from PGDs import PGD

from omegaconf import OmegaConf 
import hydra
import torch
from torch import nn

from experiments.data_utils import SirenAndOriginalDataset
from nfn.common import network_spec_from_wsfeat, WeightSpaceFeatures
from torch.utils.data import DataLoader

from PIL import Image, ImageChops, ImageEnhance
import json


cfg = OmegaConf.load("outputs/2024-02-11/22-08-04/.hydra/config.yaml")
print(cfg)

dset = SirenAndOriginalDataset(cfg.dset.siren_path, "randinit_smaller", cfg.dset.data_path)
loader = DataLoader(dset, batch_size=cfg.bs, shuffle=False, num_workers=8, drop_last=False)

# load weight features
spec = network_spec_from_wsfeat(WeightSpaceFeatures(*next(iter(loader))[0]).to("cpu"), set_all_dims=True)
nfnet = hydra.utils.instantiate(cfg.model, spec, dset_data_type=dset.data_type, compile=False).to("cuda")
nfnet.load_state_dict(torch.load("outputs/2024-02-11/22-08-04/best_nfnet.pt"))
nfnet.eval()


clf = TransformerClassifier().cuda()
clf.load_state_dict(torch.load("outputs/2024-02-13/00-09-32/best.pt"))
clf.eval()

embeddings, labels, split_points = load_data("experiments/data/fashion-embeddings.pt")
trainloader_emb, valloader_emb, testloader_emb = make_dataset(embeddings, labels, split_points)

std, mean = torch.std_mean(embeddings)
std = std.item()
mean = mean.item()
print(f"mean: {mean}, std: {std}")


maximum = torch.max(embeddings)
minimum = torch.min(embeddings)
maximum = maximum.item()
minimum = minimum.item()
print(f"max: {maximum}, min: {minimum}")

def combine_images_side_by_side(image1, image2, image3):
    """
    Combine three PIL Image objects into one, side by side.

    Parameters:
    - image1: PIL Image object.
    - image2: PIL Image object.
    - image3: PIL Image object.

    Returns:
    - A new PIL Image object containing the three images side by side.
    """
    # Calculate the total width and the maximum height
    total_width = image1.width + image2.width + image3.width
    max_height = max(image1.height, image2.height, image3.height)

    # Create a new image with the calculated dimensions
    combined_image = Image.new('RGB', (total_width, max_height))

    # Paste the images into the new image
    combined_image.paste(image1, (0, 0))
    combined_image.paste(image2, (image1.width, 0))
    combined_image.paste(image3, (image1.width + image2.width, 0))

    return combined_image

i = 0
clean_acc = 0
perturbed_acc = 0
eps_values = [0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
steps = [10, 20, 100]
perturbed_accs = []

for eps_value in eps_values:
    for step in steps:
        perturbed_acc = 0
        for x, y in testloader_emb:
            x, y = x.cuda(), y.cuda()
            x_adv = PGD(x,None,nn.CrossEntropyLoss(), y,clf, eps=eps_value, steps=step, gamma=0.01, norm='linf', randinit=True, cuda=True, cnn=False, mean=mean, std=std, minimum=minimum, maximum=maximum)
            
            # clean_logits = clf(x)
            perturbed_logits = clf(x_adv)

            #get preds for both clean and perturbed
            # pred_y = clean_logits.argmax(dim=-1)
            pred_y_adv = perturbed_logits.argmax(dim=-1)

            # clean_acc += (pred_y == y).float().mean().item()
            perturbed_acc += (pred_y_adv == y).float().mean().item()
            # if i == 0:
            #     inr_out = nfnet.embedding_to_out(x)
            #     inr_out_adv = nfnet.embedding_to_out(x_adv)
            #     imgs_inr = unprocess_img_arr(inr_out.cpu().detach().numpy())
            #     imgs_adv = unprocess_img_arr(inr_out_adv.cpu().detach().numpy())
            #     for i in range(2):
            #         img_inr = Image.fromarray(imgs_inr[i])
            #         img_adv = Image.fromarray(imgs_adv[i])
            #         #difference in images using PIL
            #         diff = ImageChops.difference(img_inr, img_adv)
            #         enhancer = ImageEnhance.Contrast(diff)
            #         enhanced_diff = enhancer.enhance(2)
            #         combined = combine_images_side_by_side(img_inr, img_adv, enhanced_diff)
            #         print (f"True: {y[i]}")
            #         print (f"Predicted: {pred_y[i]}")
            #         print (f"Predicted Adv: {pred_y_adv[i]}")
            #         print("Clean Image, Perturbed Image, Difference Image:")
            #         display(combined)
            # i += 1

        print(f"eps: {eps_value}, step_size: {step}")
        print(f"Perturbed accuracy: {perturbed_acc / len(testloader_emb) * 100:.2f}%")
        # make an object to store the results
        datapoint = {
            "eps": eps_value,
            "steps": step,
            "perturbed_acc": perturbed_acc / len(testloader_emb)
        }
        perturbed_accs.append(datapoint)

        
# save the perturbed accuracy results to a json file
with open("fashion_perturbed_accs", "w") as f:
    json.dump(perturbed_accs, f)

# print(f"Clean accuracy: {clean_acc / len(testloader_emb)}")
# print(f"Perturbed accuracy: {perturbed_acc / len(testloader_emb)}")
# print the clean and perturbed accuracy in percentage and rounded to 2 decimal places
# print(f"Clean accuracy: {clean_acc / len(testloader_emb) * 100:.2f}%")
# print(f"Perturbed accuracy: {perturbed_acc / len(testloader_emb) * 100:.2f}%")