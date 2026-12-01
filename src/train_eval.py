"""Training, calibration, latency benchmarking, and evaluation for TerraVision AI."""

import gc
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import CLASSES, get_device, get_logger
from src.models import build_model

logger = get_logger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class EuroSATDataset(Dataset):
    """PyTorch Dataset returning compact uint8 (3, 64, 64) CHW tensors for zero-PIL GPU preprocessing."""

    def __init__(self, df: pd.DataFrame, transform=None):
        self.labels = torch.tensor(df["label_idx"].astype(int).tolist(), dtype=torch.long)
        self.transform = transform
        paths = df["abs_path"].tolist()
        first = np.asarray(Image.open(paths[0]).convert("RGB"), dtype=np.uint8)
        buf = np.empty((len(paths),) + first.shape, dtype=np.uint8)
        buf[0] = first
        for i, p in enumerate(paths[1:], start=1):
            with Image.open(p) as im:
                buf[i] = np.asarray(im.convert("RGB"), dtype=np.uint8)
        # (N, C, H, W) uint8 tensor (~232 MB total for 18.9k train images)
        self.tensors = torch.from_numpy(buf).permute(0, 3, 1, 2).contiguous()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.tensors[idx], self.labels[idx]


def _prep_gpu_batch(
    xb: torch.Tensor, device: torch.device, img_size: int, is_train: bool
) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    x = xb.to(device, non_blocking=True).float() / 255.0
    if x.shape[-1] != img_size or x.shape[-2] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    if is_train:
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[3])
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])
    return (x - mean) / std


def get_transforms(img_size: int = 128) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[float, pd.DataFrame]:
    """Compute Expected Calibration Error (ECE) and bin reliability stats."""
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == labels).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    n = len(labels)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            ece += (cnt / n) * abs(avg_acc - avg_conf)
            rows.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": cnt,
                    "avg_confidence": round(avg_conf, 4),
                    "avg_accuracy": round(avg_acc, 4),
                }
            )
    return round(float(ece), 4), pd.DataFrame(rows)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: DataLoader, device: torch.device, img_size: int = 128
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on DataLoader and return (probs, preds, targets)."""
    model.eval()
    all_probs, all_targets = [], []
    for xb, yb in loader:
        xb = _prep_gpu_batch(xb, device, img_size=img_size, is_train=False)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(yb.numpy())
    probs_arr = np.vstack(all_probs)
    targets_arr = np.concatenate(all_targets)
    preds_arr = probs_arr.argmax(axis=1)
    return probs_arr, preds_arr, targets_arr


def benchmark_cpu_latency(model: nn.Module, img_size: int = 128, n_runs: int = 40) -> float:
    """Measure average single-image CPU inference latency in milliseconds."""
    cpu_model = model.to(torch.device("cpu"))
    cpu_model.eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        for _ in range(5):
            _ = cpu_model(dummy)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = cpu_model(dummy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    return round(float(elapsed_ms), 2)


def train_and_evaluate_model(
    arch: str,
    splits_df: pd.DataFrame,
    epochs: int = 8,
    batch_size: int = 128,
    img_size: int = 128,
    seed: int = 42,
) -> Dict[str, object]:
    """Train a CNN architecture on MPS/CPU with early stopping on validation loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    train_tf, eval_tf = get_transforms(img_size)

    tr_df = splits_df[splits_df["split"] == "train"]
    va_df = splits_df[splits_df["split"] == "val"]
    te_df = splits_df[splits_df["split"] == "test"]

    tr_loader = DataLoader(EuroSATDataset(tr_df), batch_size=batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(EuroSATDataset(va_df), batch_size=batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(EuroSATDataset(te_df), batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(arch, num_classes=len(CLASSES), pretrained=True).to(device)
    lr = 1e-3 if arch == "custom_cnn" else 3e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state = None
    patience_ctr = 0
    history: List[Dict[str, float]] = []

    logger.info("Training %s on device=%s for up to %d epochs", arch, device.type, epochs)
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb = _prep_gpu_batch(xb, device, img_size=img_size, is_train=True)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            tr_correct += int((logits.argmax(1) == yb).sum().item())
            tr_total += len(yb)

        # Validation
        model.eval()
        va_loss_sum, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb = _prep_gpu_batch(xb, device, img_size=img_size, is_train=False)
                yb = yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss_sum += float(loss.item()) * len(yb)
                va_correct += int((logits.argmax(1) == yb).sum().item())
                va_total += len(yb)

        scheduler.step()
        tr_loss = tr_loss_sum / tr_total
        va_loss = va_loss_sum / va_total
        tr_acc = tr_correct / tr_total
        va_acc = va_correct / va_total
        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss, 4),
                "val_loss": round(va_loss, 4),
                "train_acc": round(tr_acc, 4),
                "val_acc": round(va_acc, 4),
            }
        )
        logger.info(
            "%s epoch %d/%d | tr_loss=%.4f tr_acc=%.4f | va_loss=%.4f va_acc=%.4f",
            arch, ep, epochs, tr_loss, tr_acc, va_loss, va_acc,
        )

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= 4:
                break

    train_time_sec = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    # Validation metrics (for model selection)
    va_probs, va_preds, va_targets = evaluate_loader(model, va_loader, device, img_size=img_size)
    va_acc_final = float(accuracy_score(va_targets, va_preds))
    _, _, va_f1, _ = precision_recall_fscore_support(va_targets, va_preds, average="macro", zero_division=0)

    # Holdout Test metrics
    te_probs, te_preds, te_targets = evaluate_loader(model, te_loader, device, img_size=img_size)
    te_acc = float(accuracy_score(te_targets, te_preds))
    te_p, te_r, te_f1, _ = precision_recall_fscore_support(
        te_targets, te_preds, average="macro", zero_division=0
    )
    ece, cal_df = compute_ece(te_probs, te_targets, n_bins=10)
    cm = confusion_matrix(te_targets, te_preds)
    cls_rep = classification_report(
        te_targets, te_preds, target_names=CLASSES, output_dict=True, zero_division=0
    )
    cpu_ms = benchmark_cpu_latency(model, img_size=img_size)
    num_params = sum(p.numel() for p in model.parameters())

    del tr_loader, va_loader, te_loader, model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return {
        "arch": arch,
        "device_trained": device.type,
        "num_params": int(num_params),
        "epochs_ran": len(history),
        "train_time_sec": train_time_sec,
        "val_accuracy": round(va_acc_final, 4),
        "val_macro_f1": round(float(va_f1), 4),
        "test_accuracy": round(te_acc, 4),
        "test_macro_precision": round(float(te_p), 4),
        "test_macro_recall": round(float(te_r), 4),
        "test_macro_f1": round(float(te_f1), 4),
        "test_ece": ece,
        "cpu_latency_ms_per_image": cpu_ms,
        "history": history,
        "confusion_matrix": cm.tolist(),
        "per_class_report": cls_rep,
        "calibration_bins": cal_df,
        "test_probs": te_probs,
        "test_preds": te_preds,
        "test_targets": te_targets,
        "state_dict": best_state,
    }
