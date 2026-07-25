import cv2

MODEL_PATH = "models/sr_models/EDSR_x4.pb"


def upscale(input_path, output_path):

    img = cv2.imread(input_path)

    if img is None:
        raise ValueError("Invalid image")

    h, w = img.shape[:2]

    # Downscale if image is too large (prevents OpenCV crash)
    if max(h, w) > 1500:
        scale = 1500 / max(h, w)
        img = cv2.resize(img, (int(w*scale), int(h*scale)))

    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    sr.readModel(MODEL_PATH)
    sr.setModel("edsr", 4)

    result = sr.upsample(img)

    cv2.imwrite(output_path, result)

    print("Super resolution saved:", output_path)