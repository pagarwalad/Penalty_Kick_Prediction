"""Training loop: weighted cross-entropy, macro-F1 early stopping.

Reconstructed from the report's training description. Selection is on
macro-averaged F1 rather than accuracy — with 68.5% of the modelling set being
a single class, accuracy rewards a model that ignores penalties and red cards
entirely, which is the opposite of what this task wants.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .model import CLASSES, FoulLSTM, class_weights


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = len(CLASSES)) -> float:
    """Unweighted mean of per-class F1. Classes absent from both arrays score 0."""
    scores = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(scores))


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int = len(CLASSES)) -> np.ndarray:
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    trues, preds = [], []
    for x, y in loader:
        logits = model(x.to(device))
        preds.append(logits.argmax(dim=1).cpu().numpy())
        trues.append(y.numpy())
    y_true = np.concatenate(trues) if trues else np.array([])
    y_pred = np.concatenate(preds) if preds else np.array([])
    acc = float((y_true == y_pred).mean()) if y_true.size else 0.0
    return acc, macro_f1(y_true, y_pred), confusion(y_true, y_pred)


def train(train_loader: DataLoader, val_loader: DataLoader, input_dim: int,
          label_counts: Counter, *, epochs: int = 100, lr: float = 1e-3,
          patience: int = 15, out_dir: Path = Path("artifacts"),
          device: str | None = None) -> dict:
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir.mkdir(parents=True, exist_ok=True)

    model = FoulLSTM(input_dim=input_dim).to(device_t)
    weights = class_weights(label_counts).to(device_t)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    best = {"macro_f1": -1.0, "epoch": -1}
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device_t), y.to(device_t)
            optimiser.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimiser.step()
            running += loss.item() * x.size(0)

        train_loss = running / max(len(train_loader.dataset), 1)
        val_acc, val_f1, _ = evaluate(model, val_loader, device_t)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_acc": val_acc, "val_macro_f1": val_f1})
        print(f"epoch {epoch:3d}  loss {train_loss:.4f}  val_acc {val_acc:.3f}  "
              f"val_macro_f1 {val_f1:.3f}")

        if val_f1 > best["macro_f1"]:
            best = {"macro_f1": val_f1, "epoch": epoch}
            stale = 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            stale += 1
            if stale >= patience:
                print(f"early stopping at epoch {epoch}; best was epoch {best['epoch']}")
                break

    return {"best": best, "history": history, "checkpoint": out_dir / "best.pt"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True,
                   help="Directory of prebuilt .npz clip features (see dataset.py)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    args = p.parse_args()

    from .dataset import build_dataloaders   # imported lazily; needs the extracted corpus

    train_loader, val_loader, test_loader, meta = build_dataloaders(
        args.features, batch_size=args.batch_size)

    result = train(train_loader, val_loader, meta["input_dim"], meta["label_counts"],
                   epochs=args.epochs, lr=args.lr, out_dir=args.out)

    device_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FoulLSTM(input_dim=meta["input_dim"]).to(device_t)
    model.load_state_dict(torch.load(result["checkpoint"], map_location=device_t))
    acc, f1, cm = evaluate(model, test_loader, device_t)

    print(f"\ntest accuracy {acc:.3f}   macro-F1 {f1:.3f}")
    print("confusion matrix (rows = actual, cols = predicted)")
    print("            " + "".join(f"{c[:9]:>11}" for c in CLASSES))
    for name, row in zip(CLASSES, cm):
        print(f"{name:>12}" + "".join(f"{v:>11}" for v in row))


if __name__ == "__main__":
    main()
