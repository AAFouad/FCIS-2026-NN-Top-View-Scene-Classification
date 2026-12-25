import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from .config import CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS, NUM_CLASSES, DataConfig
from .transforms import get_backend, get_train_transforms, get_tta_views, get_val_transforms


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


class TopViewDataset(Dataset):
    def __init__(self, df, images_dir, transform=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.is_test = is_test
        self.image_ids = self.df["image_id"].astype(str).tolist()

        if not is_test:
            if "target" in self.df.columns:
                self.targets = self.df["target"].astype(int).tolist()
            else:
                self.targets = [CLASS_TO_IDX[lbl] for lbl in self.df["label"].astype(str)]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        with Image.open(self.images_dir / f"{img_id}.jpg") as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            arr = np.asarray(img, dtype=np.uint8)

        if self.transform is not None:
            x = self.transform(arr)
        else:
            x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float() / 255.0

        if self.is_test:
            return x, img_id
        return x, torch.tensor(self.targets[idx], dtype=torch.long)


def get_dataloaders(cfg: DataConfig):
    folds_path = cfg.artifacts_dir / "folds.csv"
    if not folds_path.exists():
        raise FileNotFoundError(
            f"{folds_path} not found. Run `python -m preprocessing.eda_and_split --data-dir <PATH>` first."
        )

    train_images_dir = cfg.resolve_train_images_dir()
    if not train_images_dir.is_dir():
        raise FileNotFoundError(f"Training images directory not found: {train_images_dir}")

    folds_df = pd.read_csv(folds_path, dtype={"image_id": str, "label": str})

    test_images_dir = cfg.resolve_test_images_dir()
    test_csv = cfg.resolve_test_csv()
    test_df = None
    if test_images_dir is not None:
        if test_csv is not None:
            test_df = pd.read_csv(test_csv, dtype={"image_id": str})
        else:
            test_ids = sorted(
                p.stem
                for p in test_images_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".jpg"
            )
            if test_ids:
                test_df = pd.DataFrame({"image_id": test_ids})

    fold_stats = None
    stats_path = cfg.artifacts_dir / "norm_stats.json"
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            fold_stats = json.load(f)

    mean, std = cfg.get_norm_stats(fold_stats)
    backend = get_backend(cfg.backend)

    train_df = folds_df[folds_df["fold"] != cfg.val_fold].reset_index(drop=True)
    val_df = folds_df[folds_df["fold"] == cfg.val_fold].reset_index(drop=True)

    train_tf = get_train_transforms(cfg.img_size, mean, std, cfg.aug_level, cfg.backend)
    val_tf = get_val_transforms(cfg.img_size, mean, std, cfg.backend)

    train_ds = TopViewDataset(train_df, train_images_dir, transform=train_tf)
    val_ds = TopViewDataset(val_df, train_images_dir, transform=val_tf)

    gen = torch.Generator().manual_seed(cfg.seed + cfg.val_fold)
    pin = cfg.pin_memory and torch.cuda.is_available()
    persistent = cfg.num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        drop_last=cfg.drop_last_train and len(train_ds) >= cfg.batch_size,
        worker_init_fn=_worker_init,
        generator=gen,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        worker_init_fn=_worker_init,
        persistent_workers=persistent,
    )

    test_loader = None
    if test_df is not None and len(test_df) > 0:
        test_ds = TopViewDataset(test_df, test_images_dir, transform=val_tf, is_test=True)
        test_loader = DataLoader(
            test_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin,
            worker_init_fn=_worker_init,
            persistent_workers=persistent,
        )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "mean": mean,
        "std": std,
        "backend": backend,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
    }


class MixupCutmix:
    # batch-level Mixup/CutMix to help scratch models avoid overfitting
    def __init__(
        self,
        num_classes=NUM_CLASSES,
        mixup_alpha=0.4,
        cutmix_alpha=0.8,
        prob=0.5,
        switch_prob=0.5,
        label_smoothing=0.05,
    ):
        self.num_classes = num_classes
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob
        self.label_smoothing = label_smoothing

    def _to_soft(self, targets):
        off = self.label_smoothing / self.num_classes
        on = 1.0 - self.label_smoothing + off
        y = torch.full((targets.size(0), self.num_classes), off, device=targets.device)
        y.scatter_(1, targets.view(-1, 1), on)
        return y

    def __call__(self, images, targets):
        y_soft = self._to_soft(targets)
        if random.random() >= self.prob or images.size(0) < 2:
            return images, y_soft

        perm = torch.randperm(images.size(0), device=images.device)
        use_cutmix = self.cutmix_alpha > 0 and (self.mixup_alpha <= 0 or random.random() < self.switch_prob)

        if use_cutmix:
            lam = float(np.random.beta(self.cutmix_alpha, self.cutmix_alpha))
            _, _, h, w = images.shape
            cut_r = np.sqrt(1.0 - lam)
            ch, cw = int(h * cut_r), int(w * cut_r)
            cy, cx = random.randint(0, h - 1), random.randint(0, w - 1)
            y1, y2 = max(0, cy - ch // 2), min(h, cy + ch // 2)
            x1, x2 = max(0, cx - cw // 2), min(w, cx + cw // 2)

            mixed = images.clone()
            mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
            lam = 1.0 - ((y2 - y1) * (x2 - x1)) / float(h * w)
            return mixed, lam * y_soft + (1.0 - lam) * y_soft[perm]

        lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
        mixed = lam * images + (1.0 - lam) * images[perm]
        return mixed, lam * y_soft + (1.0 - lam) * y_soft[perm]


def soft_cross_entropy(logits, soft_targets):
    return -(soft_targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


@torch.no_grad()
def predict_with_tta(model, test_loader, device, tta_mode="d4_8"):
    if test_loader is None:
        raise ValueError("test_loader is None (no test images found).")

    model.eval()
    all_ids = []
    all_probs = []

    for images, img_ids in test_loader:
        images = images.to(device, non_blocking=True)
        views = get_tta_views(images, tta_mode=tta_mode)

        probs_sum = None
        for v in views:
            p = F.softmax(model(v), dim=-1)
            probs_sum = p if probs_sum is None else probs_sum + p

        all_probs.append((probs_sum / len(views)).cpu().numpy())
        all_ids.extend(list(img_ids))

    probs = np.concatenate(all_probs, axis=0)
    preds = [IDX_TO_CLASS[int(i)] for i in probs.argmax(axis=1)]
    return all_ids, probs, preds


def save_submission(image_ids, pred_labels, test_csv_path, output_path):
    sub = pd.DataFrame({"image_id": list(image_ids), "label": list(pred_labels)})
    if test_csv_path is not None and Path(test_csv_path).is_file():
        test_df = pd.read_csv(test_csv_path, dtype={"image_id": str})
        sub = test_df[["image_id"]].merge(sub, on="image_id", how="left")
        assert len(sub) == len(test_df), "Row count doesn't match test.csv"

    assert not sub["label"].isna().any(), "Submission has missing predictions"
    assert set(sub["label"]).issubset(set(CLASS_NAMES)), "Invalid class label found"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output_path, index=False)
    return sub
