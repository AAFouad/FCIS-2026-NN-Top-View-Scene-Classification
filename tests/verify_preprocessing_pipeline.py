import shutil
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from preprocessing import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    NUM_CLASSES,
    DataConfig,
    MixupCutmix,
    get_dataloaders,
    get_tta_views,
    predict_with_tta,
    run_eda_and_split,
    save_submission,
    seed_everything,
    soft_cross_entropy,
)
from preprocessing.visualize_aug import plot_augmentations, plot_class_counts


def make_dummy_dataset(root, per_class=6, n_test=11):
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "test").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    rows = []
    idx = 0

    for cls_idx, cls in enumerate(CLASS_NAMES):
        for j in range(per_class):
            img_id = f"{idx:012x}"
            if cls_idx == 1 and j == 0:
                # near-grayscale sample
                g = rng.integers(80, 180, size=(256, 256), dtype=np.uint8)
                arr = np.stack([g, g, g], axis=-1)
            else:
                color = np.array([(cls_idx * 23) % 255, (cls_idx * 53) % 255, (cls_idx * 97) % 255])
                arr = np.clip(color + rng.integers(-25, 25, size=(256, 256, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(root / "data" / f"{img_id}.jpg", quality=90)
            rows.append({"image_id": img_id, "label": cls})
            idx += 1

    # duplicate of the first image to make sure duplicates stay in the same fold
    dup_id = f"{idx:012x}"
    shutil.copyfile(root / "data" / f"{0:012x}.jpg", root / "data" / f"{dup_id}.jpg")
    rows.append({"image_id": dup_id, "label": CLASS_NAMES[0]})
    pd.DataFrame(rows).to_csv(root / "labels.csv", index=False)

    test_rows = []
    for k in range(n_test):
        tid = f"ff{k:010x}"
        arr = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
        Image.fromarray(arr).save(root / "test" / f"{tid}.jpg", quality=90)
        test_rows.append({"image_id": tid})

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(root / "test.csv", index=False)
    sub = test_df.copy()
    sub["label"] = "baseball_field"
    sub.to_csv(root / "sample_submission.csv", index=False)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(3, NUM_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


def run_checks():
    seed_everything(42)
    tmp = Path(tempfile.mkdtemp(prefix="topview_check_"))
    try:
        data_dir = tmp / "kaggle_data"
        art_dir = tmp / "artifacts"
        make_dummy_dataset(data_dir)

        # 1. EDA & K-Fold split
        cfg = DataConfig(data_dir=data_dir, artifacts_dir=art_dir, n_splits=5, seed=42)
        report = run_eda_and_split(cfg)
        assert report["n_train"] == 11 * 6 + 1
        assert report["train_info"]["near_grayscale_count"] >= 1
        assert report["exact_duplicate_groups"] >= 1

        folds_df = pd.read_csv(art_dir / "folds.csv", dtype={"image_id": str})
        f0 = int(folds_df.loc[folds_df["image_id"] == f"{0:012x}", "fold"].iloc[0])
        f_dup = int(folds_df.loc[folds_df["image_id"] == f"{66:012x}", "fold"].iloc[0])
        assert f0 == f_dup, "Duplicate ended up in different folds!"
        print("1. EDA & duplicate-safe split: OK")

        # 2. DataLoaders (scratch vs pretrained, all aug levels)
        for mode in ("scratch", "pretrained"):
            for aug in ("none", "light", "medium", "strong"):
                c = DataConfig(
                    data_dir=data_dir,
                    artifacts_dir=art_dir,
                    val_fold=0,
                    img_size=224 if mode == "pretrained" else 256,
                    norm_mode=mode,
                    aug_level=aug,
                    batch_size=8,
                    num_workers=0,
                )
                loaders = get_dataloaders(c)
                if mode == "pretrained":
                    assert loaders["mean"] == IMAGENET_MEAN
                else:
                    assert loaders["mean"] != IMAGENET_MEAN

                x, y = next(iter(loaders["train"]))
                xv, yv = next(iter(loaders["val"]))
                assert x.shape == (8, 3, c.img_size, c.img_size)
                assert torch.isfinite(x).all() and torch.isfinite(xv).all()

        print(f"2. DataLoaders & transforms ({loaders['backend']} backend): OK")

        # 3. Mixup / CutMix
        mixup = MixupCutmix(prob=1.0)
        model = TinyModel()
        mx, sy = mixup(x, y)
        assert mx.shape == x.shape and sy.shape == (8, NUM_CLASSES)
        loss = soft_cross_entropy(model(mx), sy)
        assert torch.isfinite(loss)
        print("3. Mixup/CutMix & soft loss: OK")

        # 4. D4 TTA & submission format
        assert len(get_tta_views(xv, "d4_4")) == 4
        assert len(get_tta_views(xv, "d4_8")) == 8
        ids, probs, preds = predict_with_tta(model, loaders["test"], device="cpu", tta_mode="d4_8")
        assert len(ids) == 11 and probs.shape == (11, NUM_CLASSES)
        sub = save_submission(ids, preds, data_dir / "test.csv", tmp / "submission.csv")
        assert len(sub) == 11
        print("4. D4 TTA & submission export: OK")

        # 5. Visualization plots
        p1 = plot_augmentations(c, art_dir / "aug_grid.png", n_augs=3)
        p2 = plot_class_counts(art_dir / "folds.csv", art_dir / "class_dist.png")
        assert p1.exists() and p2.exists()
        print("5. Visualization plots: OK")

        # 6. Flat ./data-only layout (no labels.csv, no test/, no test.csv; labels from artifacts/folds.csv)
        flat_root = tmp / "flat_project"
        flat_data_dir = flat_root / "data"
        shutil.copytree(data_dir / "data", flat_data_dir)
        flat_cfg = DataConfig(
            data_dir=flat_data_dir,
            artifacts_dir=art_dir,
            val_fold=0,
            img_size=256,
            norm_mode="scratch",
            aug_level="medium",
            batch_size=8,
            num_workers=0,
        )
        assert flat_cfg.resolve_train_images_dir() == flat_data_dir
        assert flat_cfg.resolve_labels_csv() is None
        assert flat_cfg.resolve_test_csv() is None
        assert flat_cfg.resolve_test_images_dir() is None

        flat_loaders = get_dataloaders(flat_cfg)
        assert flat_loaders["test"] is None
        fx, fy = next(iter(flat_loaders["train"]))
        fxv, fyv = next(iter(flat_loaders["val"]))
        assert fx.shape == (8, 3, 256, 256) and torch.isfinite(fx).all() and torch.isfinite(fxv).all()

        p3 = plot_augmentations(flat_cfg, art_dir / "aug_grid_flat.png", n_augs=2)
        assert p3.exists()

        flat_report = run_eda_and_split(flat_cfg)
        assert flat_report["n_train"] == 11 * 6 + 1
        assert flat_report["n_test"] == 0
        assert flat_report["test_info"] is None
        print("6. Flat ./data-only layout (labels from artifacts/folds.csv, optional test): OK")

        print("\nAll checks passed!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_checks()
