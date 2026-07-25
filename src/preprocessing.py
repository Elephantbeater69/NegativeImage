import os
import cv2

RAW_DIR = r"C:\Users\yashas\negativeimageproject\data\raw_images"
NEG_DIR = r"C:\Users\yashas\negativeimageproject\data\synthetic_negatives"

os.makedirs(NEG_DIR, exist_ok=True)

def create_negative(img_path, save_path):
    img = cv2.imread(img_path)

    if img is None:
        return

    negative = 255 - img
    cv2.imwrite(save_path, negative)

def process_all():
    count = 0

    for file in os.listdir(RAW_DIR):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            input_path = os.path.join(RAW_DIR, file)
            output_path = os.path.join(NEG_DIR, file)

            create_negative(input_path, output_path)
            count += 1

    print(f"Created {count} synthetic negatives!")

if __name__ == "__main__":
    process_all()
