import os
import cv2
import torch
from torch.utils.data import Dataset


VALID_EXT = (".png", ".jpg", ".jpeg", ".bmp")


class NegativeDataset(Dataset):
    def __init__(self, neg_dir, pos_dir, size=256):
        self.neg_dir = neg_dir
        self.pos_dir = pos_dir
        self.size = size

        neg_files = sorted([f for f in os.listdir(neg_dir) if f.lower().endswith(VALID_EXT)])
        pos_files = sorted([f for f in os.listdir(pos_dir) if f.lower().endswith(VALID_EXT)])

        # match only files present in BOTH folders
        self.files = [f for f in neg_files if f in pos_files]

        if len(self.files) == 0:
            raise RuntimeError(
                "No matching image pairs found.\n"
                "Make sure filenames in both folders are identical."
            )

        print(f"Dataset loaded with {len(self.files)} pairs")

    def __len__(self):
        return len(self.files)

    def load_img(self, path):
        img = cv2.imread(path)

        if img is None:
            raise ValueError(f"Failed to load image: {path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size))
        img = img.astype("float32") / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)

        return img

    def __getitem__(self, idx):
        name = self.files[idx]

        neg_path = os.path.join(self.neg_dir, name)
        pos_path = os.path.join(self.pos_dir, name)

        neg = self.load_img(neg_path)
        pos = self.load_img(pos_path)

        return neg, pos
