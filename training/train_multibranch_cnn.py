import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

from models import MultiBranchCNN
from preprocessing import (
    CLASS_NAMES,
    NUM_CLASSES,
    DataConfig,
    MixupCutmix,
    get_dataloaders,
    predict_with_tta,
    save_submission,
    seed_everything,
    soft_cross_entropy,
)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def build_lr_lambda(total_epochs: int, warmup_epochs: int, min_lr_ratio: float = 0.01):
    warmup = min(max(0, warmup_epochs), max(0, total_epochs - 1))

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        if warmup > 0:
            denom = max(1, total_epochs - warmup)
            progress = min(1.0, float(epoch_idx - warmup + 1) / float(denom))
        else:
            denom = max(1, total_epochs - 1)
            progress = min(1.0, float(epoch_idx) / float(denom))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


def build_optimizer(model: nn.Module, lr: float, weight_decay: float):
    # Apply weight decay to conv/linear weights, not BatchNorm scales or biases
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    mixup,
    device,
    use_amp: bool,
    stem_frozen: bool = False,
):
    model.train()
    if stem_frozen:
        model.stem.eval()

    total_loss, correct, total = 0.0, 0, 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        mixed_images, soft_targets = mixup(images, targets)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(mixed_images)
            loss = soft_cross_entropy(logits, soft_targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == soft_targets.argmax(dim=1)).sum().item()
        total += batch_size

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp: bool, return_per_class: bool = False):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        preds = logits.argmax(dim=1)
        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        correct += (preds == targets).sum().item()
        total += batch_size

        if return_per_class:
            for c in range(NUM_CLASSES):
                mask = targets == c
                n_c = int(mask.sum().item())
                if n_c > 0:
                    class_total[c] += n_c
                    class_correct[c] += int((preds[mask] == c).sum().item())

    avg_loss = total_loss / total
    avg_acc = correct / total
    if not return_per_class:
        return avg_loss, avg_acc

    per_class = {
        CLASS_NAMES[c]: round(class_correct[c] / class_total[c], 4) if class_total[c] > 0 else 0.0
        for c in range(NUM_CLASSES)
    }
    return avg_loss, avg_acc, per_class


def main():
    parser = argparse.ArgumentParser(
        description="Train a from-scratch Inception-style MultiBranchCNN."
    )
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--artifacts-dir", default="./artifacts")
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument(
        "--aug-level", default="medium", choices=("none", "light", "medium", "strong")
    )
    parser.add_argument("--mixup-prob", type=float, default=0.5)
    parser.add_argument("--mixup-cooldown", type=int, default=5)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--tta-mode", default="d4_8", choices=("none", "d4_4", "d4_8"))
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision.")
    parser.add_argument(
        "--init-from-standard-cnn",
        default=None,
        help="Optional StandardCNN checkpoint path to warm-start stem Blocks 1-2 (ablation only).",
    )
    parser.add_argument(
        "--freeze-stem-epochs",
        type=int,
        default=0,
        help="Epochs to keep the warm-started stem frozen before full end-to-end fine-tuning.",
    )
    parser.add_argument("--skip-test", action="store_true", help="Skip test TTA & submission export.")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load data using the shared preprocessing pipeline (train-only fold stats)
    cfg = DataConfig(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        val_fold=args.val_fold,
        seed=args.seed,
        img_size=256,
        norm_mode="scratch",
        aug_level=args.aug_level,
        tta_mode=args.tta_mode,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    loaders = get_dataloaders(cfg)

    # 2. Build MultiBranchCNN from scratch (or optionally warm-start stem from StandardCNN)
    model = MultiBranchCNN(num_classes=NUM_CLASSES, dropout=args.dropout).to(device)
    init_mode = "from_scratch"
    if args.init_from_standard_cnn:
        freeze_initially = args.freeze_stem_epochs > 0
        n_loaded = model.load_stem_from_standard_cnn(
            args.init_from_standard_cnn,
            map_location=device,
            freeze_stem=freeze_initially,
        )
        init_mode = f"stem_warmstart({args.init_from_standard_cnn})"
        print(
            f"Loaded {n_loaded} stem tensors from {args.init_from_standard_cnn} "
            f"(freeze_stem_epochs={args.freeze_stem_epochs})"
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"MultiBranchCNN ({n_params:,} params) | device={device} | amp={use_amp} | "
        f"backend={loaders['backend']} | fold={args.val_fold} | init={init_mode}"
    )

    val_criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(args.epochs, args.warmup_epochs),
    )
    scaler = make_grad_scaler(enabled=use_amp)

    mixup = MixupCutmix(
        num_classes=NUM_CLASSES,
        mixup_alpha=0.4,
        cutmix_alpha=0.8,
        prob=args.mixup_prob,
        switch_prob=0.5,
        label_smoothing=args.label_smoothing,
    )
    cooldown_start = (
        args.epochs - args.mixup_cooldown + 1
        if args.mixup_prob > 0 and args.mixup_cooldown > 0 and args.epochs >= 15
        else args.epochs + 1
    )

    # 3. Training loop
    best_acc = -1.0
    best_epoch = 0
    ckpt_path = out_dir / f"multibranch_cnn_fold{args.val_fold}.pt"
    history = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()

        # Unfreeze warm-started stem after warmup epochs if requested
        stem_frozen = bool(args.init_from_standard_cnn and epoch <= args.freeze_stem_epochs)
        if args.init_from_standard_cnn and args.freeze_stem_epochs > 0 and epoch == args.freeze_stem_epochs + 1:
            model.set_stem_trainable(True)
            print(f"Epoch {epoch:02d}: unfroze stem for full end-to-end fine-tuning.")

        # Disable Mixup/CutMix in final cooldown epochs (keeps label smoothing)
        mixup.prob = 0.0 if epoch >= cooldown_start else args.mixup_prob
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            scaler,
            mixup,
            device,
            use_amp=use_amp,
            stem_frozen=stem_frozen,
        )
        val_loss, val_acc = evaluate(model, loaders["val"], val_criterion, device, use_amp=use_amp)
        scheduler.step()

        ep_sec = time.time() - ep_start
        mark = ""
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            mark = " *"

        history.append(
            {
                "epoch": epoch,
                "lr": round(current_lr, 6),
                "mixup_prob": mixup.prob,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "seconds": round(ep_sec, 1),
            }
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({ep_sec:4.1f}s) | lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}{mark}"
        )

    total_min = (time.time() - start_time) / 60.0
    print(f"\nBest Val Accuracy: {best_acc:.4f} at epoch {best_epoch} ({total_min:.1f} min total)")
    print(f"Saved checkpoint to {ckpt_path}")

    # 4. Evaluate best checkpoint per-class & save training history
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    best_val_loss, best_val_acc, per_class_acc = evaluate(
        model, loaders["val"], val_criterion, device, use_amp=use_amp, return_per_class=True
    )
    print("\nPer-class Validation Accuracy (best checkpoint):")
    for cls_name, acc in per_class_acc.items():
        print(f"  {cls_name:<20s}: {acc:.4f}")

    history_path = out_dir / f"multibranch_cnn_fold{args.val_fold}_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": "MultiBranchCNN",
                "num_params": n_params,
                "init_mode": init_mode,
                "val_fold": args.val_fold,
                "best_epoch": best_epoch,
                "best_val_loss": round(best_val_loss, 5),
                "best_val_acc": round(best_val_acc, 5),
                "per_class_val_acc": per_class_acc,
                "total_minutes": round(total_min, 2),
                "config": vars(args),
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"Saved training history to {history_path}")

    # 5. Predict on test set with D4 TTA & export submission
    if not args.skip_test:
        sub_path = out_dir / f"multibranch_cnn_fold{args.val_fold}_submission.csv"
        ids, _, preds = predict_with_tta(model, loaders["test"], device=device, tta_mode=args.tta_mode)
        sub = save_submission(ids, preds, cfg.data_dir / "test.csv", sub_path)
        print(f"Saved submission ({len(sub)} rows, tta={args.tta_mode}) to {sub_path}")


if __name__ == "__main__":
    main()
