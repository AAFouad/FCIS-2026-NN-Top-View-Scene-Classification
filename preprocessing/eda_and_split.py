import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS, DataConfig


def get_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_dhash(img, hash_size=8):
    # simple difference hash to spot near-duplicate images
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = "".join("1" if x else "0" for x in diff.flatten())
    return f"{int(bits, 2):016x}"


def inspect_folder(image_ids, folder, collect_rgb=False):
    missing = []
    corrupt = []
    modes = Counter()
    sizes = Counter()
    file_kb = []
    near_gray = []
    brightness = []
    contrast = []

    md5_map = {}
    dhash_map = {}
    rgb_stats = {}

    for img_id in image_ids:
        path = folder / f"{img_id}.jpg"
        if not path.exists():
            missing.append(img_id)
            continue

        file_kb.append(path.stat().st_size / 1024.0)
        md5_map[img_id] = get_md5(path)

        try:
            with Image.open(path) as img:
                img.load()
                img = ImageOps.exif_transpose(img)
                modes[img.mode] += 1
                sizes[f"{img.width}x{img.height}"] += 1
                dhash_map[img_id] = get_dhash(img)

                arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0

                # check if image is almost grayscale (low difference across R, G, B)
                spread = float(np.mean(arr.max(axis=2) - arr.min(axis=2)))
                if spread < 0.03:
                    near_gray.append(img_id)

                gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
                brightness.append(float(gray.mean()))
                contrast.append(float(gray.std()))

                if collect_rgb:
                    flat = arr.reshape(-1, 3)
                    c_sum = flat.sum(axis=0, dtype=np.float64)
                    c_sq = np.square(flat, dtype=np.float64).sum(axis=0, dtype=np.float64)
                    rgb_stats[img_id] = np.concatenate([c_sum, c_sq, [float(flat.shape[0])]])
        except Exception as e:
            corrupt.append(f"{img_id}: {e}")

    summary = {
        "total": len(image_ids),
        "missing": len(missing),
        "corrupt": len(corrupt),
        "modes": dict(modes),
        "resolutions": dict(sizes),
        "file_size_kb": {
            "min": round(float(np.min(file_kb)), 2) if file_kb else 0.0,
            "median": round(float(np.median(file_kb)), 2) if file_kb else 0.0,
            "max": round(float(np.max(file_kb)), 2) if file_kb else 0.0,
        },
        "near_grayscale_count": len(near_gray),
        "near_grayscale_sample": near_gray[:10],
        "brightness_mean": round(float(np.mean(brightness)), 4) if brightness else 0.0,
        "contrast_mean": round(float(np.mean(contrast)), 4) if contrast else 0.0,
    }
    return summary, md5_map, dhash_map, rgb_stats


def find_duplicates(hash_map):
    groups = defaultdict(list)
    for img_id, h in hash_map.items():
        groups[h].append(img_id)
    return [ids for ids in groups.values() if len(ids) > 1]


def compute_fold_stats(df, rgb_stats, n_splits):
    # compute mean and std on training split only to avoid leakage
    stats = {}
    for fold in range(n_splits):
        train_ids = df.loc[df["fold"] != fold, "image_id"].tolist()
        total_sum = np.zeros(3, dtype=np.float64)
        total_sq = np.zeros(3, dtype=np.float64)
        total_px = 0.0

        for img_id in train_ids:
            v = rgb_stats[img_id]
            total_sum += v[0:3]
            total_sq += v[3:6]
            total_px += v[6]

        mean = total_sum / total_px
        var = np.maximum(total_sq / total_px - mean ** 2, 1e-12)
        std = np.sqrt(var)
        stats[f"fold_{fold}"] = {
            "mean": [round(float(x), 6) for x in mean],
            "std": [round(float(x), 6) for x in std],
        }
    return stats


def run_eda_and_split(cfg: DataConfig, group_duplicates=True):
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_images_dir = cfg.resolve_train_images_dir()
    if not train_images_dir.is_dir():
        raise FileNotFoundError(f"Training images directory not found: {train_images_dir}")

    labels_csv = cfg.resolve_labels_csv()
    folds_csv = cfg.artifacts_dir / "folds.csv"
    if labels_csv is not None:
        train_df = pd.read_csv(labels_csv, dtype=str)
    elif folds_csv.is_file():
        folds_existing = pd.read_csv(folds_csv, dtype=str)
        if not {"image_id", "label"}.issubset(folds_existing.columns):
            raise ValueError(f"{folds_csv} is missing required columns 'image_id' and 'label'")
        train_df = folds_existing[["image_id", "label"]].copy()
    else:
        raise FileNotFoundError(
            f"Neither labels.csv (in {cfg.data_dir}) nor {folds_csv} was found."
        )

    if train_df.isna().any().any():
        raise ValueError("labels.csv has missing values")
    if train_df["image_id"].duplicated().any():
        raise ValueError("labels.csv has duplicate image_ids")

    bad_labels = set(train_df["label"].unique()) - set(CLASS_NAMES)
    if bad_labels:
        raise ValueError(f"Unknown labels found: {bad_labels}")

    train_df["target"] = train_df["label"].map(CLASS_TO_IDX).astype(int)
    class_counts = train_df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()

    train_info, train_md5, train_dhash, rgb_stats = inspect_folder(
        train_df["image_id"].tolist(), train_images_dir, collect_rgb=True
    )
    if train_info["missing"] > 0 or train_info["corrupt"] > 0:
        raise RuntimeError(f"Train folder has missing/corrupt images: {train_info}")

    test_images_dir = cfg.resolve_test_images_dir()
    test_csv = cfg.resolve_test_csv()
    test_ids = []
    test_info = None
    test_overlap = []

    if test_images_dir is not None:
        if test_csv is not None:
            test_df = pd.read_csv(test_csv, dtype=str)
            test_ids = test_df["image_id"].tolist()
        else:
            test_ids = sorted(
                p.stem
                for p in test_images_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".jpg"
            )

        if test_ids:
            test_info, test_md5, _, _ = inspect_folder(
                test_ids, test_images_dir, collect_rgb=False
            )
            if test_info["missing"] > 0 or test_info["corrupt"] > 0:
                raise RuntimeError(f"Test folder has missing/corrupt images: {test_info}")
            train_md5_set = set(train_md5.values())
            test_overlap = [i for i, h in test_md5.items() if h in train_md5_set]

    exact_dups = find_duplicates(train_md5)
    near_dups = find_duplicates(train_dhash)

    # if near duplicates exist, keep them in the same fold so val score stays honest
    train_df["dhash"] = train_df["image_id"].map(train_dhash)
    train_df["fold"] = -1

    if group_duplicates and len(near_dups) > 0:
        splitter = StratifiedGroupKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)
        split_name = "StratifiedGroupKFold"
        splits = splitter.split(train_df, train_df["target"], groups=train_df["dhash"])
    else:
        splitter = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)
        split_name = "StratifiedKFold"
        splits = splitter.split(train_df, train_df["target"])

    for fold_idx, (_, val_idx) in enumerate(splits):
        train_df.loc[val_idx, "fold"] = fold_idx

    fold_stats = compute_fold_stats(train_df, rgb_stats, cfg.n_splits)

    folds_out = train_df[["image_id", "label", "target", "fold"]]
    folds_out.to_csv(cfg.artifacts_dir / "folds.csv", index=False)

    with open(cfg.artifacts_dir / "norm_stats.json", "w", encoding="utf-8") as f:
        json.dump(fold_stats, f, indent=2)

    with open(cfg.artifacts_dir / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_names": CLASS_NAMES,
                "class_to_idx": CLASS_TO_IDX,
                "idx_to_class": {str(k): v for k, v in IDX_TO_CLASS.items()},
            },
            f,
            indent=2,
        )

    report = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_ids)),
        "class_counts": {k: int(v) for k, v in class_counts.items()},
        "train_info": train_info,
        "test_info": test_info,
        "exact_duplicate_groups": len(exact_dups),
        "near_duplicate_groups": len(near_dups),
        "train_test_exact_overlap": len(test_overlap),
        "split_strategy": split_name,
        "n_splits": cfg.n_splits,
        "seed": cfg.seed,
        "fold_norm_stats": fold_stats,
    }

    with open(cfg.artifacts_dir / "eda_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--artifacts-dir", default="./artifacts")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = DataConfig(
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        n_splits=args.n_splits,
        seed=args.seed,
    )
    res = run_eda_and_split(cfg)
    print(f"Done! Train: {res['n_train']} | Test: {res['n_test']}")
    print(f"Split: {res['split_strategy']} ({res['n_splits']} folds)")
    print(f"Train sizes: {res['train_info']['resolutions']}")
    print(f"Near-grayscale images: {res['train_info']['near_grayscale_count']}")
    print(f"Duplicates (exact / near): {res['exact_duplicate_groups']} / {res['near_duplicate_groups']}")
    print(f"Fold 0 RGB stats: {res['fold_norm_stats']['fold_0']}")
