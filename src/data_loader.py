from pathlib import Path

import cv2
import kagglehub
import numpy as np
import pandas as pd
import pydicom
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image
from tqdm import tqdm

from src.transforms import test_transform, train_transform
from src.utils import ROOT


class PneumoniaDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None):
        self.dataframe = dataframe
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        patient_id = self.dataframe.loc[idx, "patientId"]
        img_path = str(self.img_dir / f"{patient_id}.png")
        image = decode_image(img_path, mode=ImageReadMode.GRAY)
        label = torch.tensor(self.dataframe.loc[idx, "target"], dtype=torch.float32)
        if self.transform:
            image = self.transform(image)
        return image, label


def get_raw_dir(config):
    if config["data"]["raw_dir"]:
        return ROOT / config["data"]["raw_dir"]
    return Path(kagglehub.competition_download("rsna-pneumonia-detection-challenge"))


def get_png_dir(config):
    png_dir = ROOT / Path(config["data"]["png_dir"]).expanduser()
    png_dir.mkdir(parents=True, exist_ok=True)
    return png_dir


def convert_dicom(dicom_path, png_path, img_size):
    """Menyimpan citra DICOM sebagai PNG dan mengembalikan metadata pasien."""
    dicom = pydicom.dcmread(dicom_path)

    if not png_path.exists():
        image = cv2.resize(
            dicom.pixel_array, (img_size, img_size), interpolation=cv2.INTER_AREA
        )
        cv2.imwrite(str(png_path), image)

    return {
        "patientId": dicom_path.stem,
        "view": dicom.ViewPosition,
        "sex": dicom.PatientSex,
        "age": int(dicom.PatientAge),
    }


def load_patients(config):
    """Membuat tabel satu baris per pasien dan dictionary bounding box."""
    raw_dir = get_raw_dir(config)
    png_dir = get_png_dir(config)
    labels_df = pd.read_csv(raw_dir / "stage_2_train_labels.csv")
    class_df = pd.read_csv(raw_dir / "stage_2_detailed_class_info.csv")

    patient_df = labels_df.groupby("patientId").agg(
        target=("Target", "max"), n_boxes=("x", "count")
    )
    patient_df = patient_df.reset_index()
    patient_df = patient_df.merge(class_df.drop_duplicates(), on="patientId")

    boxes = {}
    for row in labels_df[labels_df["Target"] == 1].itertuples():
        if row.patientId not in boxes:
            boxes[row.patientId] = []
        boxes[row.patientId].append([row.x, row.y, row.width, row.height])

    if config["quick_test"]:
        patient_df, _ = train_test_split(
            patient_df,
            train_size=1500,
            stratify=patient_df["class"],
            random_state=config["seed"],
        )
        patient_df = patient_df.sort_values("patientId").reset_index(drop=True)

    records = []
    for patient_id in tqdm(patient_df["patientId"], desc="Membaca DICOM"):
        dicom_path = raw_dir / "stage_2_train_images" / f"{patient_id}.dcm"
        png_path = png_dir / f"{patient_id}.png"
        records.append(convert_dicom(dicom_path, png_path, config["data"]["img_size"]))
    patient_df = patient_df.merge(pd.DataFrame(records), on="patientId")

    # Ada beberapa umur yang tidak masuk akal (lebih dari 100 tahun)
    patient_df.loc[patient_df["age"] > 100, "age"] = np.nan
    return patient_df, boxes


def split_patients(patient_df, seed):
    """Membagi data 70/15/15, seimbang berdasarkan kelas dan posisi foto."""
    patient_df["group"] = patient_df["class"] + "_" + patient_df["view"]

    train_df, temp_df = train_test_split(
        patient_df, test_size=0.3, stratify=patient_df["group"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["group"], random_state=seed
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    return train_df, val_df, test_df


def get_dataloader(dataframe, config, train=False):
    if train:
        transform = train_transform
    else:
        transform = test_transform

    dataset = PneumoniaDataset(dataframe, get_png_dir(config), transform)
    return DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=train,
        num_workers=config["data"]["num_workers"],
    )
