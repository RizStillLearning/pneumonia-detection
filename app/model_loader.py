import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.gradcam import create_cam, get_heatmap
from src.model import load_trained_model
from src.transforms import test_transform

MODEL_PATH = ROOT / "outputs" / "models" / "best_model.pt"
THRESHOLD_PATH = ROOT / "outputs" / "models" / "threshold.json"
METRICS_PATH = ROOT / "outputs" / "logs" / "metrik_test.csv"
IMG_SIZE = 512

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    return load_trained_model(MODEL_PATH, device)


def load_threshold():
    with open(THRESHOLD_PATH) as file:
        return json.load(file)["threshold"]


def load_metrics():
    return pd.read_csv(METRICS_PATH, index_col=0)["Nilai"]


def read_dicom(file_bytes):
    dicom = pydicom.dcmread(io.BytesIO(file_bytes))
    image = dicom.pixel_array

    # Beberapa alat menyimpan citra lebih dari 8 bit
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # Pada MONOCHROME1 warna hitam dan putih terbalik
    if dicom.PhotometricInterpretation == "MONOCHROME1":
        image = 255 - image
    return image


def read_image(file_name, file_bytes):
    """Membaca file PNG, JPG, atau DICOM menjadi citra grayscale."""
    if file_name.lower().endswith(".dcm"):
        return read_dicom(file_bytes)

    buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("isi file bukan citra PNG atau JPG")
    return image


def predict(model, image, method):
    """Menghitung skor pneumonia dan heatmap untuk satu citra grayscale."""
    resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    input_image = test_transform(torch.from_numpy(resized).unsqueeze(0))

    with torch.no_grad():
        output = model(input_image.unsqueeze(0).to(device))
    score = torch.sigmoid(output).item()

    with create_cam(model, method) as cam:
        heatmap = get_heatmap(cam, input_image, device)
    return score, heatmap


def create_overlay(image, heatmap, opacity):
    """Menumpuk heatmap berwarna di atas citra asli."""
    height, width = image.shape
    heatmap = cv2.resize(heatmap, (width, height))
    heatmap = (heatmap * 255).astype(np.uint8)
    color_map = cv2.applyColorMap(heatmap, cv2.COLORMAP_INFERNO)
    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(rgb_image, 1 - opacity, color_map, opacity, 0)
