import cv2
import os
import re
from config import OUTPUT_MODE, IMAGE_EXTENSIONS

print("🚀 Starting Aadhaar Preprocessing...\n")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed_dataset")

os.makedirs(PROCESSED_DIR, exist_ok=True)

if not os.path.exists(DATASET_DIR):
    print("❌ Dataset folder not found.")
    exit()


def natural_sort_key(filename):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', filename)]


images = sorted(os.listdir(DATASET_DIR), key=natural_sort_key)

total = 0
success = 0

for image_name in images:

    if not image_name.lower().endswith(IMAGE_EXTENSIONS):
        continue

    total += 1

    image_path = os.path.join(DATASET_DIR, image_name)
    image = cv2.imread(image_path)

    if image is None:
        print(f"⚠ Skipping unreadable file: {image_name}")
        continue

    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        gray = cv2.fastNlMeansDenoising(gray, None, 30, 7, 21)

        if OUTPUT_MODE == "gray":
            processed = gray
        elif OUTPUT_MODE == "binary":
            processed = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                2
            )
        else:
            processed = gray

        save_path = os.path.join(PROCESSED_DIR, image_name)
        cv2.imwrite(save_path, processed)

        print(f"✅ Processed: {image_name}")
        success += 1

    except Exception as e:
        print(f"❌ Error processing {image_name}: {e}")

print("\n=================================")
print(f"Total Images Found: {total}")
print(f"Successfully Processed: {success}")
print("=================================")