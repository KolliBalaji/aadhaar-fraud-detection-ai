import os
import cv2
import pandas as pd
import re
from datetime import datetime
from config import IMAGE_EXTENSIONS, DATE_FORMAT

print("\n📊 Starting Metadata Generation...\n")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed_dataset")
METADATA_DIR = os.path.join(PROJECT_ROOT, "metadata")
METADATA_FILE = os.path.join(METADATA_DIR, "image_metadata.csv")

os.makedirs(METADATA_DIR, exist_ok=True)


def natural_sort_key(filename):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', filename)]


images = sorted(os.listdir(PROCESSED_DIR), key=natural_sort_key)

data = []

for image_name in images:

    if not image_name.lower().endswith(IMAGE_EXTENSIONS):
        continue

    image_path = os.path.join(PROCESSED_DIR, image_name)
    image = cv2.imread(image_path)

    if image is None:
        continue

    height, width = image.shape[:2]
    size_kb = round(os.path.getsize(image_path) / 1024, 2)

    data.append({
        "image_name": image_name,
        "width": width,
        "height": height,
        "file_size_kb": size_kb,
        "processed_timestamp": datetime.now().strftime(DATE_FORMAT)
    })

    print(f"✅ Metadata extracted: {image_name}")

df = pd.DataFrame(data)
df.to_csv(METADATA_FILE, index=False)

print("\n=================================")
print("🎉 Metadata Saved Successfully")
print("=================================")