"""Train and evaluate MobileNetV2 for authentic vs counterfeit medicine barcode classification."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 8
LR = 6e-4


def build_dataloaders():
    """Create train, val, and test DataLoaders."""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.86, 1.05), fill=(255, 255, 255)),
            transforms.ColorJitter(brightness=0.18, contrast=0.18),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_ds = datasets.ImageFolder(DATASET_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATASET_DIR / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(DATASET_DIR / "test", transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, train_ds.class_to_idx


def build_model(num_classes: int = 2) -> nn.Module:
    """Load pretrained MobileNetV2 and replace classifier head."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = False
    # Unfreeze the last 3 feature blocks for Barcode + QR fine-tuning
    for param in model.features[-3:].parameters():
        param.requires_grad = True

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(in_features, num_classes),
    )
    return model


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """Run evaluation loop and return loss, accuracy, true labels, and predictions."""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    return avg_loss, acc, np.array(all_labels), np.array(all_preds)


def save_plots(history: dict, cm: np.ndarray, class_names: list[str]) -> None:
    """Save training curves and confusion matrix for the assignment report."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["train_acc"], label="Train Acc")
    axes[1].plot(history["val_acc"], label="Val Acc")
    axes[1].set_title("Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(MODELS_DIR / "training_history.png", dpi=150)
    plt.close(fig)

    fig_cm, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (Test Set)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig_cm.colorbar(im, ax=ax)
    fig_cm.tight_layout()
    fig_cm.savefig(MODELS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig_cm)


def calibrate_temperature(model: nn.Module, loader, device: torch.device) -> float:
    """Fit a scalar temperature on validation logits to calibrate softmax confidence."""
    model.eval()
    logits_list = []
    labels_list = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits_list.append(model(images))
            labels_list.append(labels.to(device))

    all_logits = torch.cat(logits_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0)

    log_temp = nn.Parameter(torch.zeros(1, device=device))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def _eval():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.5, 5.0)
        loss = criterion(all_logits / temp, all_labels)
        loss.backward()
        return loss

    optimizer.step(_eval)
    return float(torch.exp(log_temp).clamp(0.5, 5.0).item())


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")

    train_loader, val_loader, test_loader, class_to_idx = build_dataloaders()
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    print(f"[Train] Classes: {class_to_idx}")

    model = build_model(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        correct = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / len(train_loader.dataset)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    temperature = calibrate_temperature(model, val_loader, device)
    print(f"[Calibration] Optimal temperature T = {temperature:.4f}")

    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    print(f"\n[Test] Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f}")
    report_str = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report_str)

    cm = confusion_matrix(y_true, y_pred)
    save_plots(history, cm, class_names)

    ckpt_path = MODELS_DIR / "mobilenetv2_barcode.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_to_idx": class_to_idx,
            "test_accuracy": test_acc,
            "temperature": temperature,
        },
        ckpt_path,
    )

    ts_path = MODELS_DIR / "mobilenetv2_barcode.pt"
    try:
        model_cpu = model.eval().cpu()
        traced = torch.jit.trace(model_cpu, torch.randn(1, 3, 224, 224))
        traced.save(str(ts_path))
        print(f"[Export] Saved TorchScript model to {ts_path}")
    except Exception as exc:
        print(f"[Export] TorchScript export skipped: {exc}")

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "test_accuracy": test_acc,
                "test_loss": test_loss,
                "temperature": temperature,
                "class_to_idx": class_to_idx,
                "confusion_matrix": cm.tolist(),
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"[Train] Saved model to {ckpt_path}")


if __name__ == "__main__":
    main()
