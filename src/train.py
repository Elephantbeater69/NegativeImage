import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import vgg16, VGG16_Weights
import os

from dataset import NegativeDataset
from model import UNetAutoencoder


# ---------------- CONFIG ----------------
NEG_DIR = "data/synthetic_negatives"
POS_DIR = "data/raw_images"

BATCH_SIZE = 2
EPOCHS = 10
LR = 1e-5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LOAD_MODEL_PATH = "models/model_324_v3_refined.pth"
SAVE_MODEL_PATH = "models/model_324_v4_ssim_refined.pth"
# ----------------------------------------


# ---------- Perceptual Loss -------------
class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.DEFAULT).features[:16]
        for p in vgg.parameters():
            p.requires_grad = False

        self.vgg = vgg.to(DEVICE)
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        return self.l1(self.vgg(pred), self.vgg(target))


# ---------- Edge Loss -------------------
class EdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()

        sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32)
        sobel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32)

        self.register_buffer("sx", sobel_x.view(1,1,3,3))
        self.register_buffer("sy", sobel_y.view(1,1,3,3))

        self.l1 = nn.L1Loss()

    def forward(self, pred, target):

        px = F.conv2d(pred, self.sx.repeat(3,1,1,1), padding=1, groups=3)
        py = F.conv2d(pred, self.sy.repeat(3,1,1,1), padding=1, groups=3)

        tx = F.conv2d(target, self.sx.repeat(3,1,1,1), padding=1, groups=3)
        ty = F.conv2d(target, self.sy.repeat(3,1,1,1), padding=1, groups=3)

        return self.l1(px, tx) + self.l1(py, ty)


# ---------- Detail Loss -----------------
class DetailLoss(nn.Module):
    def __init__(self):
        super().__init__()

        lap = torch.tensor([[0,-1,0],
                            [-1,4,-1],
                            [0,-1,0]], dtype=torch.float32)

        self.register_buffer("lap", lap.view(1,1,3,3))
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):

        pred_lap = F.conv2d(pred, self.lap.repeat(3,1,1,1), padding=1, groups=3)
        target_lap = F.conv2d(target, self.lap.repeat(3,1,1,1), padding=1, groups=3)

        return self.l1(pred_lap, target_lap)


# ---------- SSIM Loss -------------------
class SSIMLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def gaussian(self, window_size, sigma):
        gauss = torch.Tensor([
            torch.exp(torch.tensor(-(x - window_size//2)**2 / float(2*sigma**2)))
            for x in range(window_size)
        ])
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window @ _1D_window.t()
        window = _2D_window.expand(channel,1,window_size,window_size).contiguous()
        return window

    def forward(self, img1, img2):

        window_size = 11
        channel = img1.size(1)

        window = self.create_window(window_size, channel).to(img1.device)

        mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

        return 1 - ssim_map.mean()


# ---------- Dataset ---------------------
dataset = NegativeDataset(NEG_DIR, POS_DIR)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)


# ---------- Model -----------------------
model = UNetAutoencoder().to(DEVICE)

if os.path.exists(LOAD_MODEL_PATH):
    model.load_state_dict(torch.load(LOAD_MODEL_PATH, map_location=DEVICE))
    print("Loaded previous refined model weights")


# ---------- Loss + Optimizer ------------
l1_loss = nn.L1Loss()
perc_loss = PerceptualLoss()
edge_loss = EdgeLoss()
detail_loss = DetailLoss()
ssim_loss = SSIMLoss()

optimizer = optim.Adam(model.parameters(), lr=LR)


# ---------- Training --------------------
for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for neg, pos in loader:

        neg = neg.to(DEVICE)
        pos = pos.to(DEVICE)

        pred = model(neg)

        loss = (
            1.0 * l1_loss(pred, pos)
            + 0.3 * perc_loss(pred, pos)
            + 0.15 * edge_loss(pred, pos)
            + 0.15 * detail_loss(pred, pos)
            + 0.2 * ssim_loss(pred, pos)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}  Loss: {total_loss/len(loader):.4f}")


# ---------- Save Model ------------------
torch.save(model.state_dict(), SAVE_MODEL_PATH)

print("Training complete.")
print(f"Model saved to: {SAVE_MODEL_PATH}")