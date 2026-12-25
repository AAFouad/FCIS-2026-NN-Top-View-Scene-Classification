import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .config import CLASS_NAMES, DataConfig
from .transforms import denormalize, get_train_transforms

# classes most sensitive to cropping or lighting changes
SAMPLE_CLASSES = [
    "sparse_residential",
    "medium_residential",
    "dense_residential",
    "parking_lot",
    "beach",
    "harbor",
]


def plot_augmentations(cfg: DataConfig, output_path, classes=SAMPLE_CLASSES, n_augs=5):
    folds_csv = cfg.artifacts_dir / "folds.csv"
    labels_csv = cfg.resolve_labels_csv()
    csv_path = folds_csv if folds_csv.is_file() else labels_csv
    if csv_path is None:
        raise FileNotFoundError(
            f"Neither {folds_csv} nor labels.csv (in {cfg.data_dir}) was found."
        )

    train_images_dir = cfg.resolve_train_images_dir()
    df = pd.read_csv(csv_path, dtype={"image_id": str, "label": str})

    fold_stats = None
    stats_path = cfg.artifacts_dir / "norm_stats.json"
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            fold_stats = json.load(f)

    mean, std = cfg.get_norm_stats(fold_stats)
    tf = get_train_transforms(cfg.img_size, mean, std, cfg.aug_level, cfg.backend)

    chosen = [c for c in classes if (df["label"] == c).any()]
    if not chosen:
        chosen = list(df["label"].unique()[:6])

    n_rows = len(chosen)
    n_cols = n_augs + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.6 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, cls in enumerate(chosen):
        img_id = str(df.loc[df["label"] == cls, "image_id"].iloc[0])
        with Image.open(train_images_dir / f"{img_id}.jpg") as pil_img:
            orig = np.asarray(ImageOps.exif_transpose(pil_img).convert("RGB"), dtype=np.uint8)

        axes[r, 0].imshow(orig)
        axes[r, 0].set_title(f"{cls}\n(original)", fontsize=9, fontweight="bold")
        axes[r, 0].axis("off")

        for c in range(1, n_cols):
            aug_img = denormalize(tf(orig), mean, std)
            axes[r, c].imshow(aug_img)
            if r == 0:
                axes[r, c].set_title(f"aug {c}", fontsize=9)
            axes[r, c].axis("off")

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_class_counts(folds_csv, output_path):
    df = pd.read_csv(folds_csv)
    counts = df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(range(len(counts)), counts.values, color="#2b6cb0")
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(counts.index, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Images")
    ax.set_title("Training Class Distribution")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(counts.values) * 0.01,
            str(int(val)),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--artifacts-dir", default="./artifacts")
    parser.add_argument("--aug-level", default="medium", choices=["none", "light", "medium", "strong"])
    parser.add_argument("--img-size", type=int, default=256)
    args = parser.parse_args()

    cfg = DataConfig(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        aug_level=args.aug_level,
        img_size=args.img_size,
    )
    out1 = plot_augmentations(cfg, cfg.artifacts_dir / f"aug_grid_{cfg.aug_level}.png")
    print(f"Saved: {out1}")

    folds_csv = cfg.artifacts_dir / "folds.csv"
    if folds_csv.exists():
        out2 = plot_class_counts(folds_csv, cfg.artifacts_dir / "class_distribution.png")
        print(f"Saved: {out2}")
