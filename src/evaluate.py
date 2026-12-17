import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data_loader import get_dataloader, load_patients, split_patients
from src.model import load_trained_model
from src.train import get_loss_fn, test_loop
from src.utils import get_output_dir, load_config


def find_threshold(labels, probs, target_recall):
    """Mencari threshold tertinggi yang masih mencapai target Recall."""
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    # Nilai thresholds urut dari kecil ke besar, jadi yang terakhir adalah yang tertinggi
    valid_thresholds = thresholds[recall[:-1] >= target_recall]
    return float(valid_thresholds[-1])


def calculate_metrics(labels, probs, threshold):
    preds = (probs >= threshold).astype(int)
    return {
        "AUROC": roc_auc_score(labels, probs),
        "AUPRC": average_precision_score(labels, probs),
        "Recall": recall_score(labels, preds),
        "Specificity": recall_score(labels, preds, pos_label=0),
        "Precision": precision_score(labels, preds),
        "F1": f1_score(labels, preds),
        "F2": fbeta_score(labels, preds, beta=2),
    }


def bootstrap_metrics(labels, probs, threshold, n_bootstrap, seed):
    """Menghitung metrik pada data test yang diambil sampel ulang berkali-kali."""
    rng = np.random.default_rng(seed)
    results = []
    for i in range(n_bootstrap):
        idx = rng.integers(0, len(labels), len(labels))
        results.append(calculate_metrics(labels[idx], probs[idx], threshold))
    return pd.DataFrame(results)


def get_metadata_features(df, median_age):
    features = pd.DataFrame()
    features["is_ap"] = (df["view"] == "AP").astype(int)
    features["is_male"] = (df["sex"] == "M").astype(int)
    features["age"] = df["age"].fillna(median_age) / 100
    return features


def get_baseline_probs(train_df, test_df):
    """Regresi logistik yang hanya memakai posisi foto, jenis kelamin, dan umur."""
    median_age = train_df["age"].median()
    baseline = LogisticRegression()
    baseline.fit(get_metadata_features(train_df, median_age), train_df["target"])
    return baseline.predict_proba(get_metadata_features(test_df, median_age))[:, 1]


def plot_evaluation(labels, probs, preds, baseline_probs, plot_path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    for name, scores in [("DenseNet121", probs), ("Baseline metadata", baseline_probs)]:
        RocCurveDisplay.from_predictions(labels, scores, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(labels, scores, name=name, ax=axes[1])
    axes[0].set_title("Kurva ROC")
    axes[1].set_title("Kurva Precision-Recall")

    ConfusionMatrixDisplay.from_predictions(
        labels,
        preds,
        display_labels=["Negatif", "Pneumonia"],
        cmap="Blues",
        ax=axes[2],
    )
    axes[2].set_title("Confusion matrix")

    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()


def main():
    config = load_config()
    assert torch.cuda.is_available(), "Evaluasi membutuhkan GPU CUDA"
    device = torch.device("cuda")

    model_dir = get_output_dir(config, "models")
    log_dir = get_output_dir(config, "logs")
    plot_dir = get_output_dir(config, "plots")

    patient_df, _ = load_patients(config)
    train_df, val_df, test_df = split_patients(patient_df, config["seed"])
    model = load_trained_model(model_dir / "best_model.pt", device)
    loss_fn = get_loss_fn(train_df, config["training"]["use_pos_weight"], device)

    # Threshold dipilih dari data validation, bukan dari data test
    val_loader = get_dataloader(val_df, config)
    val_loss, val_labels, val_probs = test_loop(val_loader, model, loss_fn, device)
    threshold = find_threshold(
        val_labels, val_probs, config["evaluation"]["target_recall"]
    )
    with open(model_dir / "threshold.json", "w") as file:
        json.dump({"threshold": threshold}, file)
    print(f"Threshold yang dipakai: {threshold:.4f}")

    test_loader = get_dataloader(test_df, config)
    test_loss, test_labels, test_probs = test_loop(test_loader, model, loss_fn, device)
    test_df["prob"] = test_probs
    test_df["pred"] = (test_probs >= threshold).astype(int)
    test_df.to_csv(log_dir / "prediksi_test.csv", index=False)

    bootstrap_df = bootstrap_metrics(
        test_labels,
        test_probs,
        threshold,
        config["evaluation"]["n_bootstrap"],
        config["seed"],
    )
    metrics_df = pd.DataFrame(
        {
            "Nilai": calculate_metrics(test_labels, test_probs, threshold),
            "CI bawah": bootstrap_df.quantile(0.025),
            "CI atas": bootstrap_df.quantile(0.975),
        }
    )
    metrics_df.to_csv(log_dir / "metrik_test.csv")
    print(metrics_df.round(3))

    baseline_probs = get_baseline_probs(train_df, test_df)
    print(f"AUROC baseline metadata: {roc_auc_score(test_labels, baseline_probs):.3f}")

    # Model tidak bisa menebak dari posisi foto jika AP dan PA dinilai terpisah
    view_results = {}
    for view in ["AP", "PA"]:
        view_df = test_df[test_df["view"] == view]
        view_results[view] = calculate_metrics(
            view_df["target"], view_df["prob"], threshold
        )
    view_metrics_df = pd.DataFrame(view_results)
    view_metrics_df.to_csv(log_dir / "metrik_per_posisi.csv")
    print(view_metrics_df.round(3))

    negative_df = test_df[test_df["target"] == 0]
    print("Persentase false positive per kelas negatif:")
    print((negative_df.groupby("class")["pred"].mean() * 100).round(1))

    plot_evaluation(
        test_labels,
        test_probs,
        test_df["pred"],
        baseline_probs,
        plot_dir / "evaluasi_test.png",
    )


if __name__ == "__main__":
    main()
