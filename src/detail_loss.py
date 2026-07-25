import torch
import torch.nn as nn
import torch.nn.functional as F

class DetailLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        pred_lap = F.laplacian(pred, kernel_size=3)
        target_lap = F.laplacian(target, kernel_size=3)
        return torch.mean(torch.abs(pred_lap - target_lap))