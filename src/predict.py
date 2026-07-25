import torch
import cv2
import numpy as np
from model import UNetAutoencoder
from super_resolution import upscale

# ---------------- CONFIG ----------------
MODEL_PATH = "models/model_324_v4_ssim_refined.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE = 324
# ----------------------------------------


# ---------- Load Model ----------
model = UNetAutoencoder().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()


# ---------- Preprocess ----------
def preprocess(path):

    img = cv2.imread(path)

    if img is None:
        raise ValueError("Invalid image path")

    original = img.copy()

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # resize to model input size
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))

    img = img / 255.0
    img = torch.tensor(img).permute(2,0,1).float().unsqueeze(0).to(DEVICE)

    return img, original


# ---------- Post Enhancement ----------
def enhance(image):

    # sharpening filter
    kernel = np.array([
        [0,-1,0],
        [-1,5,-1],
        [0,-1,0]
    ])

    image = cv2.filter2D(image, -1, kernel)

    # slight contrast boost
    image = cv2.convertScaleAbs(image, alpha=1.1, beta=5)

    return image


# ---------- Prediction ----------
def predict(path):

    inp, original = preprocess(path)

    with torch.no_grad():
        out = model(inp)

    out = out.squeeze().cpu().permute(1,2,0).numpy()
    out = (out * 255).astype(np.uint8)

    # resize back to original resolution
    out = cv2.resize(out, (original.shape[1], original.shape[0]))

    out = enhance(out)

    cv2.imwrite("prediction.png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))

    print("Saved as prediction.png")
    print("Output resolution:", out.shape[1], "x", out.shape[0])
    from super_resolution import upscale
    upscale("prediction.png", "prediction_sr.png")

# ---------- Run ----------
if __name__ == "__main__":

    path = input("Enter image path: ")
    predict(path)