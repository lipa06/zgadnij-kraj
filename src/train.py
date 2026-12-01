"""Wspólny kod treningu i oceny modeli.

Każdy model (CNN od zera, ResNet, ...) używa tych samych:
- transformacji zdjęć,
- pętli treningu z wczesnym zatrzymaniem (early stopping),
- metryk: accuracy, top-5 accuracy, macro-F1, macierz pomyłek,
- formatu zapisu wyników (results/<nazwa>.json),
dzięki czemu wyniki są porównywalne 1:1.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Średnie i odchylenia kolorów z ImageNet – standard dla sieci wstępnie wytrenowanych.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = 42) -> None:
    """Powtarzalność wyników (na GPU nadal możliwe drobne różnice)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- dane

class GeoDataset(Dataset):
    """Zwraca (obraz_tensor, etykieta) dla wierszy z load_splits()."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[i]


def get_transforms(img_size: int = 224, augment: bool = False):
    """Transformacje dla treningu (opcjonalnie z augmentacją) i dla oceny.

    UWAGA: celowo NIE ma RandomHorizontalFlip – odbicie lustrzane zamienia ruch
    prawostronny na lewostronny, a to jedna z najważniejszych wskazówek, gdzie zrobiono zdjęcie.
    """
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        normalize,
    ])
    if not augment:
        return eval_tf, eval_tf
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.RandomRotation(5),
        transforms.ToTensor(),
        normalize,
    ])
    return train_tf, eval_tf


def make_loaders(splits: pd.DataFrame, img_size: int = 224, augment: bool = False,
                 batch_size: int = 64, num_workers: int = 2) -> dict[str, DataLoader]:
    train_tf, eval_tf = get_transforms(img_size, augment)
    pin = torch.cuda.is_available()
    loaders = {}
    for split in ["train", "val", "test"]:
        part = splits[splits["split"] == split]
        ds = GeoDataset(part, train_tf if split == "train" else eval_tf)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                                    num_workers=num_workers, pin_memory=pin,
                                    persistent_workers=num_workers > 0)
    return loaders


def class_weights(splits: pd.DataFrame, n_classes: int) -> torch.Tensor:
    """Wagi odwrotnie proporcjonalne do liczności klas w zbiorze treningowym."""
    counts = np.bincount(splits.loc[splits["split"] == "train", "label"], minlength=n_classes)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


# ---------------------------------------------------------------- ocena

@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device) -> tuple[np.ndarray, np.ndarray]:
    """Zwraca (prawdziwe etykiety, prawdopodobieństwa klas)."""
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, k: int = 5) -> dict:
    y_pred = probs.argmax(1)
    topk = np.argsort(-probs, axis=1)[:, :k]
    return {
        "accuracy": float((y_pred == y_true).mean()),
        f"top{k}_accuracy": float((topk == y_true[:, None]).any(1).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


# ---------------------------------------------------------------- trening

def train_model(model: nn.Module, loaders: dict, epochs: int = 20, lr: float = 1e-3,
                weight_decay: float = 1e-4, loss_weights: torch.Tensor | None = None,
                patience: int = 5, checkpoint: str | Path = "best_model.pt",
                params=None, device=None) -> pd.DataFrame:
    """Trening z AdamW + cosine LR, early stopping na macro-F1 ze zbioru walidacyjnego.

    params: które parametry uczyć (domyślnie wszystkie, które mają requires_grad).
    Najlepsze wagi (wg val macro-F1) są zapisywane do `checkpoint` i wczytywane na końcu.
    Zwraca historię treningu (DataFrame: epoka, strata, metryki walidacyjne, czas).
    """
    device = device or get_device()
    model.to(device)
    params = params if params is not None else [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=loss_weights.to(device) if loss_weights is not None else None,
                                    label_smoothing=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_f1, bad_epochs = [], -1.0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss, n = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(y)
            n += len(y)
        scheduler.step()

        y_val, p_val = predict(model, loaders["val"], device)
        m = compute_metrics(y_val, p_val)
        row = {"epoch": epoch, "train_loss": total_loss / n,
               **{f"val_{k}": v for k, v in m.items()}, "seconds": time.time() - t0}
        history.append(row)
        improved = m["macro_f1"] > best_f1
        print(f"Epoka {epoch:>2}/{epochs} | loss {row['train_loss']:.3f} | val acc {m['accuracy']:.3f} "
              f"| val top5 {m['top5_accuracy']:.3f} | val F1 {m['macro_f1']:.3f} | {row['seconds']:.0f}s"
              + ("  ← najlepsza" if improved else ""))
        if improved:
            best_f1, bad_epochs = m["macro_f1"], 0
            torch.save(model.state_dict(), checkpoint)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping – brak poprawy przez {patience} epok.")
                break

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return pd.DataFrame(history)


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ---------------------------------------------------------------- wykresy i zapis

def plot_history(history: pd.DataFrame, title: str = "") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    axes[0].plot(history["epoch"], history["train_loss"], marker="o")
    axes[0].set_title("Strata treningowa"); axes[0].set_xlabel("epoka")
    for col, lab in [("val_accuracy", "accuracy"), ("val_top5_accuracy", "top-5 accuracy"), ("val_macro_f1", "macro-F1")]:
        axes[1].plot(history["epoch"], history[col], marker="o", label=lab)
    axes[1].set_title("Zbiór walidacyjny"); axes[1].set_xlabel("epoka"); axes[1].legend(); axes[1].set_ylim(0, 1)
    fig.suptitle(title)
    plt.tight_layout(); plt.show()


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, names: list[str], title: str = "") -> np.ndarray:
    """Macierz pomyłek znormalizowana wierszami (każdy wiersz = 100% zdjęć danego kraju)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)), normalize="true")
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("przewidziany kraj"); ax.set_ylabel("prawdziwy kraj"); ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    plt.tight_layout(); plt.show()
    return cm


def top_confusions(cm: np.ndarray, names: list[str], n: int = 10) -> pd.DataFrame:
    """Najczęstsze pomyłki: prawdziwy kraj → przewidziany kraj (udział zdjęć)."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    off = np.nan_to_num(off)
    idx = np.dstack(np.unravel_index(np.argsort(-off, axis=None)[:n], off.shape))[0]
    return pd.DataFrame([{"prawdziwy": names[i], "przewidziany": names[j], "udział": round(float(off[i, j]), 3)}
                         for i, j in idx if off[i, j] > 0])


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> pd.Series:
    f1 = f1_score(y_true, y_pred, average=None, labels=range(len(names)), zero_division=0)
    return pd.Series(f1, index=names).sort_values()


def save_results(name: str, metrics: dict, config: dict, history: pd.DataFrame | None = None,
                 results_dir: str | Path = "results") -> Path:
    """Zapisuje wynik eksperymentu do results/<name>.json (do późniejszego porównania modeli)."""
    path = Path(results_dir) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"name": name, "test_metrics": metrics, "config": config,
               "history": history.to_dict(orient="records") if history is not None else None}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
