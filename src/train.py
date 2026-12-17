import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from tqdm import tqdm

from src.data_loader import get_dataloader, load_patients, split_patients
from src.model import PneumoniaModel
from src.utils import get_output_dir, load_config


def train_loop(dataloader, model, loss_fn, optimizer, scaler, device):
    model.train()
    total_loss = 0

    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        # Forward
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(images).squeeze(1)
            loss = loss_fn(outputs, labels)

        # Backward
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def test_loop(dataloader, model, loss_fn, device):
    model.eval()
    total_loss = 0
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluasi", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(images).squeeze(1)
                loss = loss_fn(outputs, labels)

            total_loss += loss.item()
            all_labels.append(labels.cpu())
            all_probs.append(torch.sigmoid(outputs.float()).cpu())

    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()
    return total_loss / len(dataloader), all_labels, all_probs


def get_loss_fn(train_df, use_pos_weight, device):
    n_positive = train_df["target"].sum()
    n_negative = len(train_df) - n_positive

    if use_pos_weight:
        pos_weight = torch.tensor(n_negative / n_positive, dtype=torch.float32)
    else:
        pos_weight = torch.tensor(1.0)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))


def plot_history(history_df, plot_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for column, label in [("train_loss", "Train"), ("val_loss", "Validation")]:
        axes[0].plot(history_df["epoch"], history_df[column], marker="o", label=label)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    for column, label in [("val_auroc", "AUROC"), ("val_auprc", "AUPRC")]:
        axes[1].plot(history_df["epoch"], history_df[column], marker="o", label=label)
    axes[1].set_title("AUROC dan AUPRC validation")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()


def main():
    config = load_config()
    assert torch.cuda.is_available(), "Training membutuhkan GPU CUDA"
    device = torch.device("cuda")

    training = config["training"]
    seed = config["seed"]
    epochs = training["epochs"]
    model_dir = get_output_dir(config, "models")

    patient_df, _ = load_patients(config)
    train_df, val_df, _ = split_patients(patient_df, seed)
    train_loader = get_dataloader(train_df, config, train=True)
    val_loader = get_dataloader(val_df, config)

    torch.manual_seed(seed)
    model = PneumoniaModel().to(device)
    loss_fn = get_loss_fn(train_df, training["use_pos_weight"], device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    start_epoch = 0
    best_auprc = 0
    epochs_no_improve = 0
    history = []

    # Lanjutkan training jika sebelumnya terputus
    checkpoint_path = model_dir / "checkpoint.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"]
        best_auprc = checkpoint["best_auprc"]
        epochs_no_improve = checkpoint["epochs_no_improve"]
        history = checkpoint["history"]
        print("Checkpoint ditemukan, epoch yang sudah selesai:", start_epoch)

    for epoch in range(start_epoch, epochs):
        if epochs_no_improve >= training["patience"]:
            print("Early stopping")
            break

        torch.manual_seed(seed + epoch)
        train_loss = train_loop(train_loader, model, loss_fn, optimizer, scaler, device)
        val_loss, val_labels, val_probs = test_loop(val_loader, model, loss_fn, device)
        scheduler.step()

        val_auroc = float(roc_auc_score(val_labels, val_probs))
        val_auprc = float(average_precision_score(val_labels, val_probs))
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auroc": val_auroc,
                "val_auprc": val_auprc,
            }
        )
        print(
            f"Epoch {epoch + 1}: train loss {train_loss:.4f}, "
            f"val loss {val_loss:.4f}, val AUROC {val_auroc:.4f}, "
            f"val AUPRC {val_auprc:.4f}"
        )

        if val_auprc > best_auprc:
            best_auprc = val_auprc
            epochs_no_improve = 0
            torch.save(model.state_dict(), model_dir / "best_model.pt")
        else:
            epochs_no_improve += 1

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_auprc": best_auprc,
                "epochs_no_improve": epochs_no_improve,
                "history": history,
            },
            checkpoint_path,
        )

    print(f"AUPRC validation terbaik: {best_auprc:.4f}")
    history_df = pd.DataFrame(history)
    history_df.to_csv(get_output_dir(config, "logs") / "history.csv", index=False)
    plot_history(history_df, get_output_dir(config, "plots") / "kurva_training.png")


if __name__ == "__main__":
    main()
