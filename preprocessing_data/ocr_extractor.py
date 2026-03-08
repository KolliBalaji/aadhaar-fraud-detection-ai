import os
import re
import cv2
import pytesseract
import pandas as pd
from datetime import datetime
from config import IMAGE_EXTENSIONS, DATE_FORMAT

print("\n🔍 Starting OCR Extraction...\n")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed_dataset")
METADATA_DIR = os.path.join(PROJECT_ROOT, "metadata")
OCR_FILE = os.path.join(METADATA_DIR, "ocr_raw_text.csv")

os.makedirs(METADATA_DIR, exist_ok=True)


def natural_sort_key(filename):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', filename)]


def clean_text(text):
    text = re.sub(r'[^\w\s:/-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def extract_aadhaar(text):
    match = re.search(r'\d{4}\s?\d{4}\s?\d{4}', text)
    return match.group() if match else "Not Found"


def extract_dob(text):
    match = re.search(r'\d{2}[-/]\d{2}[-/]\d{4}', text)
    return match.group() if match else "Not Found"


def extract_gender(text):
    if re.search(r'\bMale\b', text, re.IGNORECASE):
        return "Male"
    if re.search(r'\bFemale\b', text, re.IGNORECASE):
        return "Female"
    return "Not Found"


def extract_name(text):
    match = re.search(r'Name[:\-]?\s*(.+?)\s*(DOB|Male|Female)', text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return "Not Found"


def extract_address(text):
    match = re.search(r'Address[:\-]?\s*(.+)', text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return "Not Found"


images = sorted(os.listdir(PROCESSED_DIR), key=natural_sort_key)

data = []

for image_name in images:

    if not image_name.lower().endswith(IMAGE_EXTENSIONS):
        continue

    image_path = os.path.join(PROCESSED_DIR, image_name)
    image = cv2.imread(image_path)

    if image is None:
        continue

    text = pytesseract.image_to_string(image, config='--psm 6')
    text = clean_text(text)

    data.append({
        "image_name": image_name,
        "name": extract_name(text),
        "aadhaar_number": extract_aadhaar(text),
        "dob": extract_dob(text),
        "gender": extract_gender(text),
        "address": extract_address(text),
        "processed_timestamp": datetime.now().strftime(DATE_FORMAT)
    })

    print(f"✅ OCR Completed: {image_name}")

df = pd.DataFrame(data)
df.to_csv(OCR_FILE, index=False)

print("\n=================================")
print("🎉 OCR Data Saved Successfully")
print("=================================")