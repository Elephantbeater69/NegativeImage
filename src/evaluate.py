import os
import torch
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from model import UNetAutoencoder
from dataset import NegativeDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "models/model_324_v4_ssim_refined.pth"
NEG_DIR = "data/synthetic_negatives"
POS_DIR = "data/raw_images"
OUTPUT_DIR = "outputs_eval"

os.makedirs(OUTPUT_DIR, exist_ok=True)

model = UNetAutoencoder().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

dataset = NegativeDataset(NEG_DIR, POS_DIR)

psnr_scores = []
ssim_scores = []

print("Evaluating...")

for i in range(len(dataset)):
    neg, pos = dataset[i]

    neg_input = neg.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(neg_input)

    pred = pred.squeeze().cpu().numpy().transpose(1,2,0)
    pos_np = pos.numpy().transpose(1,2,0)
    neg_np = neg.numpy().transpose(1,2,0)

    pred = np.clip(pred,0,1)

    psnr = peak_signal_noise_ratio(pos_np, pred, data_range=1.0)
    ssim = structural_similarity(pos_np, pred, channel_axis=2, data_range=1.0)

    psnr_scores.append(psnr)
    ssim_scores.append(ssim)

    combined = np.concatenate((neg_np, pred, pos_np), axis=1)
    combined = (combined*255).astype(np.uint8)

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, f"sample_{i}.png"),
        cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
    )

print("\nEvaluation Complete")
print("Average PSNR:", sum(psnr_scores)/len(psnr_scores))
print("Average SSIM:", sum(ssim_scores)/len(ssim_scores))
