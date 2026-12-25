import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn

from models import StandardCNN
from preprocessing import (
    DataConfig,
    get_dataloaders,
    predict_with_tta,
    save_submission,
    seed_everything,
)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)

        total_loss += loss.item() * targets.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train a simple educational Standard CNN.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--artifacts-dir", default="./artifacts")
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    args = parser.parse_args()

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load data using the shared preprocessing pipeline
    cfg = DataConfig(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        val_fold=args.val_fold,
        img_size=256,
        norm_mode="scratch",
        aug_level="medium",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    loaders = get_dataloaders(cfg)

    # 2. Build model, loss, optimizer, and LR scheduler
    model = StandardCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"StandardCNN ({n_params:,} params) on {device}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 3. Training loop
    best_acc = -1.0
    ckpt_path = out_dir / f"standard_cnn_fold{args.val_fold}.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, loaders["val"], criterion, device)
        scheduler.step()

        mark = ""
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)
            mark = " *"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}{mark}"
        )

    print(f"\nBest Val Accuracy: {best_acc:.4f} (saved to {ckpt_path})")

    # 4. Predict on test set with D4 TTA & export submission
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    ids, _, preds = predict_with_tta(model, loaders["test"], device=device, tta_mode="d4_8")
    sub = save_submission(ids, preds, cfg.data_dir / "test.csv", out_dir / "test_submission.csv")
    print(f"Saved submission ({len(sub)} rows) to {out_dir / 'test_submission.csv'}")


if __name__ == "__main__":
    main()
