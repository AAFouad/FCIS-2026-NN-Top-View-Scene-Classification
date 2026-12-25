"""Unified inference for all saved models in `artifacts/`."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from models import MultiBranchCNN, StandardCNN
from preprocessing import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, get_tta_views, get_val_transforms

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
CHECKPOINT_EXTS = {".pt", ".pth"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# arch -> (display_name, img_size, norm_mode, default_tta, keywords, builder)
MODEL_SPECS = {
    "multibranch_cnn": ("MultiBranchCNN", 256, "scratch", "d4_8", ("multibranch", "inception"), lambda _: MultiBranchCNN(num_classes=NUM_CLASSES)),
    "baseline_cnn": ("StandardCNN", 256, "scratch", "d4_8", ("baseline", "standard"), lambda _: StandardCNN(num_classes=NUM_CLASSES)),
}


class InferenceCancelledError(Exception):
    pass


@dataclass
class CheckpointInfo:
    path: Path
    arch: str
    display_arch: str
    img_size: int | None
    default_tta: str

    @property
    def label(self) -> str:
        return f"{self.path.name}  [{self.display_arch}{f', {self.img_size}px' if self.img_size else ''}]"


@dataclass
class PredictionResult:
    checkpoint_path: Path
    display_arch: str
    device: str
    tta_mode: str
    elapsed_sec: float
    records: list[dict]
    probs: np.ndarray

    def _save_csv(self, rows: list[dict], output_path: str | Path, cols: list[str] | None = None) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=cols).to_csv(out, index=False, encoding="utf-8")
        return out

    def save_submission_csv(self, output_path: str | Path) -> Path:
        return self._save_csv([{"image_id": r["image_id"], "label": r["label"]} for r in self.records], output_path, ["image_id", "label"])

    def save_detailed_csv(self, output_path: str | Path) -> Path:
        rows = [
            {"image_id": r["image_id"], "filename": r["filename"], "label": r["label"], "confidence": round(r["confidence"], 6),
             **{f"prob_{c}": round(float(self.probs[i, j]), 6) for j, c in enumerate(CLASS_NAMES)}}
            for i, r in enumerate(self.records)
        ]
        return self._save_csv(rows, output_path)

    def class_counts(self) -> dict[str, int]:
        return dict(Counter(r["label"] for r in self.records))


def _list_files(folder: Path, exts: set[str]) -> list[Path]:
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts), key=lambda p: p.name.lower())


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)


def inspect_checkpoint(path: str | Path) -> CheckpointInfo:
    p = Path(path)
    stem = p.stem.lower()
    arch = next((a for a, s in MODEL_SPECS.items() if any(k in stem for k in s[4])), "unknown")
    display, img_size, _, default_tta, *_ = MODEL_SPECS.get(arch, ("Unknown", None, "scratch", "none"))
    return CheckpointInfo(p, arch, display, img_size, default_tta)


def discover_checkpoints(artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR) -> list[CheckpointInfo]:
    art = Path(artifacts_dir)
    return [inspect_checkpoint(p) for p in _list_files(art, CHECKPOINT_EXTS)] if art.exists() else []


def collect_image_files(input_dir: str | Path) -> tuple[list[Path], list[str], Path]:
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input folder does not exist: {root}")
    paths = _list_files(root, IMAGE_EXTS)
    resolved = root / "test" if not paths and (root / "test").is_dir() else root
    if not (paths := paths or _list_files(resolved, IMAGE_EXTS)):
        raise FileNotFoundError(f"No images found in: {resolved}")
    ids = [p.stem for p in paths]
    id_map = dict(zip(ids, paths))
    for name in ("test.csv", "sample_submission.csv"):
        if csv_path := next((p for p in (resolved / name, resolved.parent / name) if p.is_file()), None):
            df = pd.read_csv(csv_path, dtype={"image_id": str})
            if "image_id" in df.columns and len(df) == len(paths) == len(id_map) and set(df["image_id"]) == set(id_map):
                csv_ids = df["image_id"].tolist()
                return [id_map[i] for i in csv_ids], csv_ids, resolved
    return paths, ids, resolved


class ScenePredictor:
    def __init__(self, checkpoint_path: str | Path, arch: str = "auto", device: str = "auto", artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR):
        art_dir = Path(artifacts_dir)
        self.checkpoint_path = next((p for p in (Path(checkpoint_path), art_dir / str(checkpoint_path)) if p.is_file()), None)
        if not self.checkpoint_path:
            raise FileNotFoundError(f"Checkpoint not found: '{checkpoint_path}' (checked {art_dir})")

        self.arch = inspect_checkpoint(self.checkpoint_path).arch if arch == "auto" else arch
        if self.arch not in MODEL_SPECS:
            raise ValueError(f"Unsupported arch '{self.arch}'. Choose from: {', '.join(MODEL_SPECS)}")

        self.display_arch, self.img_size, norm_mode, self.default_tta, _, builder = MODEL_SPECS[self.arch]
        self.device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        model = builder(self.checkpoint_path)
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state)
        self.model = model.to(self.device)
        self.model.eval()

        mean, std, self.norm_source = IMAGENET_MEAN, IMAGENET_STD, ("ImageNet (pretrained)" if norm_mode == "pretrained" else "ImageNet fallback")
        if norm_mode != "pretrained":
            m = re.search(r"fold(\d+)", self.checkpoint_path.stem.lower())
            key = f"fold_{m.group(1) if m else 0}"
            for p in (self.checkpoint_path.parent / "norm_stats.json", art_dir / "norm_stats.json"):
                if p.is_file() and key in (stats := json.loads(p.read_text(encoding="utf-8"))):
                    mean, std, self.norm_source = tuple(stats[key]["mean"]), tuple(stats[key]["std"]), f"norm_stats.json ({key})"
                    break
        self.transform = get_val_transforms(img_size=self.img_size, mean=mean, std=std)

    @torch.no_grad()
    def predict_folder(self, input_dir: str | Path, tta_mode: str = "auto", batch_size: int | None = None, progress_callback=None, cancel_event=None) -> PredictionResult:
        t0 = time.perf_counter()
        eff_tta = self.default_tta if tta_mode == "auto" else tta_mode
        paths, image_ids, _ = collect_image_files(input_dir)
        bs = batch_size or 32
        all_probs, records = [], []

        for i in range(0, len(paths), bs):
            if cancel_event and cancel_event.is_set():
                raise InferenceCancelledError("Cancelled.")
            batch_paths, batch_ids = paths[i : i + bs], image_ids[i : i + bs]
            imgs = torch.stack([self.transform(_load_rgb(p)) for p in batch_paths]).to(self.device)
            views = get_tta_views(imgs, tta_mode=eff_tta)
            batch_probs = (sum(F.softmax(self.model(v).float(), dim=-1) for v in views) / len(views)).cpu().numpy()
            all_probs.append(batch_probs)
            for p, path, img_id in zip(batch_probs, batch_paths, batch_ids):
                top3 = np.argsort(-p, kind="stable")[:3]
                records.append({"image_id": img_id, "filename": path.name, "path": str(path), "label": CLASS_NAMES[int(top3[0])], "confidence": float(p[top3[0]]), "top3": [(CLASS_NAMES[int(k)], float(p[int(k)])) for k in top3]})
            if progress_callback:
                done = min(i + bs, len(paths))
                progress_callback(done, len(paths), f"Predicted {done}/{len(paths)} ({time.perf_counter() - t0:.1f}s)...")

        return PredictionResult(self.checkpoint_path, self.display_arch, str(self.device), eff_tta, time.perf_counter() - t0, records, np.concatenate(all_probs, axis=0))


def main():
    p = argparse.ArgumentParser(description="Run inference with a saved model in artifacts/.")
    p.add_argument("--gui", action="store_true")
    p.add_argument("--model")
    p.add_argument("--input-dir")
    p.add_argument("--output")
    p.add_argument("--arch", default="auto", choices=("auto", *MODEL_SPECS))
    p.add_argument("--tta", default="auto", choices=("auto", "none", "d4_4", "d4_8"))
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS_DIR))
    args = p.parse_args()

    if args.gui:
        from gui import launch_gui
        return launch_gui(artifacts_dir=args.artifacts_dir)
    if not args.model or not args.input_dir:
        p.error("Provide --model and --input-dir (or --gui).")

    pred = ScenePredictor(args.model, arch=args.arch, device=args.device, artifacts_dir=args.artifacts_dir)
    res = pred.predict_folder(args.input_dir, tta_mode=args.tta, progress_callback=lambda d, t, m: print(f"\r{m}", end="" if d < t else "\n", flush=True))
    out = res.save_submission_csv(args.output or f"submission_{pred.checkpoint_path.stem}.csv")
    print(f"Saved {len(res.records)} rows -> {out.resolve()}")


if __name__ == "__main__":
    main()
