import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, mannwhitneyu, wilcoxon
from tqdm import tqdm

from src.data_loader import (
    PneumoniaDataset,
    get_png_dir,
    load_patients,
    split_patients,
)
from src.gradcam import (
    create_cam,
    dice_score,
    energy_ratio,
    get_box_mask,
    get_heatmap,
    iou_score,
    pointing_game,
)
from src.model import load_trained_model
from src.transforms import test_transform
from src.utils import get_output_dir, load_config

METHODS = ["Grad-CAM", "Grad-CAM++", "Prior", "Uniform"]


def create_prior_map(train_df, boxes, img_size):
    """Rata-rata posisi bounding box pada data train."""
    prior_map = np.zeros((img_size, img_size), dtype=np.float32)
    for patient_id in train_df[train_df["target"] == 1]["patientId"]:
        prior_map += get_box_mask(boxes[patient_id], img_size)
    return prior_map / prior_map.max()


def score_heatmaps(test_df, test_dataset, boxes, cams, prior_map, device):
    """Menilai heatmap semua citra positif pada data test."""
    img_size = prior_map.shape[0]
    uniform_map = np.ones((img_size, img_size), dtype=np.float32)
    results = []

    for idx in tqdm(test_df[test_df["target"] == 1].index, desc="Grad-CAM"):
        image, label = test_dataset[idx]
        patient_id = test_df.loc[idx, "patientId"]
        mask = get_box_mask(boxes[patient_id], img_size)

        heatmaps = {
            "Grad-CAM": get_heatmap(cams["Grad-CAM"], image, device),
            "Grad-CAM++": get_heatmap(cams["Grad-CAM++"], image, device),
            "Prior": prior_map,
            "Uniform": uniform_map,
        }
        for method, heatmap in heatmaps.items():
            results.append(
                {
                    "patientId": patient_id,
                    "method": method,
                    "pointing": float(pointing_game(heatmap, mask)),
                    "energy": energy_ratio(heatmap, mask),
                    "iou": iou_score(heatmap, mask),
                    "dice": dice_score(heatmap, mask),
                    "box_area": mask.mean(),
                }
            )

    cam_df = pd.DataFrame(results)

    # Heatmap Uniform tidak punya titik tertinggi, jadi dipakai peluang titik acak masuk kotak
    is_uniform = cam_df["method"] == "Uniform"
    cam_df.loc[is_uniform, "pointing"] = cam_df.loc[is_uniform, "box_area"]
    return cam_df


def run_statistical_tests(cam_df):
    """Uji berpasangan karena semua metode dinilai pada citra yang sama."""
    results = []
    for metric in ["energy", "iou"]:
        scores = cam_df.pivot(index="patientId", columns="method", values=metric)
        for other in ["Prior", "Grad-CAM++"]:
            difference = scores["Grad-CAM"] - scores[other]
            results.append(
                {
                    "metrik": metric,
                    "pembanding": other,
                    "uji": "Wilcoxon",
                    "median_selisih": difference.median(),
                    "p_value": wilcoxon(scores["Grad-CAM"], scores[other]).pvalue,
                }
            )

    # Uji McNemar hanya melihat citra yang hasilnya berbeda antara dua metode
    pointing = cam_df.pivot(index="patientId", columns="method", values="pointing")
    only_gradcam = ((pointing["Grad-CAM"] == 1) & (pointing["Prior"] == 0)).sum()
    only_prior = ((pointing["Grad-CAM"] == 0) & (pointing["Prior"] == 1)).sum()
    n_different = int(only_gradcam + only_prior)
    results.append(
        {
            "metrik": "pointing",
            "pembanding": "Prior",
            "uji": "McNemar",
            "p_value": binomtest(int(only_gradcam), n_different).pvalue,
        }
    )
    return pd.DataFrame(results)


def summarize_groups(cam_df, test_df, log_dir):
    """Membandingkan ketepatan Grad-CAM antar kelompok citra."""
    gradcam_df = cam_df[cam_df["method"] == "Grad-CAM"].merge(
        test_df[["patientId", "view", "n_boxes", "prob", "pred"]], on="patientId"
    )
    gradcam_df["lift"] = gradcam_df["energy"] / gradcam_df["box_area"]
    gradcam_df["outcome"] = np.where(gradcam_df["pred"] == 1, "TP", "FN")
    gradcam_df["box_count"] = np.where(
        gradcam_df["n_boxes"] == 1, "1 kotak", "2+ kotak"
    )
    gradcam_df["box_size"] = pd.qcut(
        gradcam_df["box_area"], 4, labels=["sangat kecil", "kecil", "sedang", "besar"]
    )

    for column in ["outcome", "view", "box_count", "box_size"]:
        group_summary = gradcam_df.groupby(column, observed=True).agg(
            jumlah=("patientId", "count"),
            pointing_game=("pointing", "mean"),
            energy_ratio=("energy", "median"),
            lift=("lift", "median"),
        )
        group_summary.to_csv(log_dir / f"gradcam_per_{column}.csv")
        print(group_summary.round(3))

    for column, first, second in [("outcome", "TP", "FN"), ("view", "AP", "PA")]:
        first_lift = gradcam_df[gradcam_df[column] == first]["lift"]
        second_lift = gradcam_df[gradcam_df[column] == second]["lift"]
        p_value = mannwhitneyu(first_lift, second_lift).pvalue
        print(f"Lift {first} vs {second}: p = {p_value:.3g}")

    return gradcam_df


def plot_energy_ratio(cam_df, plot_path):
    energy_values = [cam_df[cam_df["method"] == method]["energy"] for method in METHODS]
    plt.figure(figsize=(8, 4))
    plt.boxplot(energy_values, showfliers=False)
    plt.xticks(range(1, len(METHODS) + 1), METHODS)
    plt.ylabel("Energy Ratio")
    plt.title("Energy Ratio tiap metode")
    plt.savefig(plot_path)
    plt.close()


def draw_boxes(ax, boxes, img_size):
    scale = img_size / 1024
    for x, y, width, height in boxes:
        rectangle = plt.Rectangle(
            (x * scale, y * scale),
            width * scale,
            height * scale,
            fill=False,
            edgecolor="cyan",
            linewidth=2,
        )
        ax.add_patch(rectangle)


def plot_heatmaps(sample_df, test_dataset, boxes, cam, device, title, plot_path):
    """Baris atas berisi citra asli, baris bawah berisi citra dengan heatmap."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
    for ax in axes.flat:
        ax.axis("off")

    for i, idx in enumerate(sample_df.index):
        patient_id = sample_df.loc[idx, "patientId"]
        image, label = test_dataset[idx]
        heatmap = get_heatmap(cam, image, device)
        png_path = test_dataset.img_dir / f"{patient_id}.png"
        png = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)

        for ax in axes[:, i]:
            ax.imshow(png, cmap="gray")
            draw_boxes(ax, boxes.get(patient_id, []), png.shape[0])
        axes[0, i].set_title(f"prob = {sample_df.loc[idx, 'prob']:.2f}")
        axes[1, i].imshow(heatmap, cmap="inferno", alpha=0.4)

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()


def main():
    config = load_config()
    assert torch.cuda.is_available(), "Evaluasi membutuhkan GPU CUDA"
    device = torch.device("cuda")
    img_size = config["data"]["img_size"]
    seed = config["seed"]

    log_dir = get_output_dir(config, "logs")
    plot_dir = get_output_dir(config, "plots")
    prediction_path = log_dir / "prediksi_test.csv"
    assert prediction_path.exists(), "Jalankan python -m src.evaluate terlebih dahulu"

    patient_df, boxes = load_patients(config)
    train_df, _, _ = split_patients(patient_df, seed)
    test_df = pd.read_csv(prediction_path)
    test_dataset = PneumoniaDataset(test_df, get_png_dir(config), test_transform)

    model_path = get_output_dir(config, "models") / "best_model.pt"
    model = load_trained_model(model_path, device)
    cams = {
        "Grad-CAM": create_cam(model, "Grad-CAM"),
        "Grad-CAM++": create_cam(model, "Grad-CAM++"),
    }

    prior_map = create_prior_map(train_df, boxes, img_size)
    cam_df = score_heatmaps(test_df, test_dataset, boxes, cams, prior_map, device)
    cam_df.to_csv(log_dir / "skor_gradcam.csv", index=False)

    cam_summary = cam_df.groupby("method").agg(
        pointing_game=("pointing", "mean"),
        energy_ratio=("energy", "median"),
        iou=("iou", "median"),
        dice=("dice", "median"),
    )
    cam_summary.to_csv(log_dir / "ringkasan_gradcam.csv")
    print(cam_summary.round(3))

    statistics_df = run_statistical_tests(cam_df)
    statistics_df.to_csv(log_dir / "uji_statistik.csv", index=False)
    print(statistics_df)

    gradcam_df = summarize_groups(cam_df, test_df, log_dir)
    plot_energy_ratio(cam_df, plot_dir / "energy_ratio.png")

    # Contoh TP diurutkan dari Energy Ratio, contoh FN dan FP diambil acak
    energy = gradcam_df.set_index("patientId")["energy"]
    test_df["energy"] = test_df["patientId"].map(energy)
    is_positive = test_df["target"] == 1
    is_detected = test_df["pred"] == 1
    tp_df = test_df[is_positive & is_detected].sort_values("energy")
    fn_df = test_df[is_positive & ~is_detected]
    fp_df = test_df[~is_positive & is_detected]
    fn_samples = fn_df.sample(min(4, len(fn_df)), random_state=seed)
    fp_samples = fp_df.sample(min(4, len(fp_df)), random_state=seed)

    examples = [
        (tp_df.tail(4), "TP dengan heatmap terbaik", "tp_terbaik.png"),
        (tp_df.head(4), "TP dengan heatmap terburuk", "tp_terburuk.png"),
        (fn_samples, "False negative", "fn.png"),
        (fp_samples, "False positive", "fp.png"),
    ]
    cam = cams["Grad-CAM"]
    for sample_df, title, filename in examples:
        plot_path = plot_dir / filename
        plot_heatmaps(sample_df, test_dataset, boxes, cam, device, title, plot_path)


if __name__ == "__main__":
    main()
