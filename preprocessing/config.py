from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# 11 competition classes in alphabetical order
CLASS_NAMES = [
    "baseball_field",
    "beach",
    "dense_residential",
    "farmland",
    "forest",
    "harbor",
    "medium_residential",
    "parking_lot",
    "river",
    "sparse_residential",
    "storage_tanks",
]

NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: name for i, name in enumerate(CLASS_NAMES)}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DataConfig:
    data_dir: str = "./data"
    artifacts_dir: str = "./artifacts"

    n_splits: int = 5
    val_fold: int = 0
    seed: int = 42

    # keep >= 224 so thin details like parking lot lines don't disappear
    img_size: int = 256
    norm_mode: str = "scratch"  # "scratch" or "pretrained"
    aug_level: str = "medium"   # "none", "light", "medium", "strong"
    tta_mode: str = "d4_8"      # "none", "d4_4", "d4_8"
    backend: str = "auto"       # "auto", "albumentations", "native"

    batch_size: int = 32
    num_workers: int = 2
    pin_memory: bool = True
    drop_last_train: bool = True

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        self.artifacts_dir = Path(self.artifacts_dir)
        if self.img_size < 128:
            raise ValueError("img_size should be at least 128 (recommended: 224 or 256).")
        if not (0 <= self.val_fold < self.n_splits):
            raise ValueError(f"val_fold must be between 0 and {self.n_splits - 1}.")

    def _has_nested_layout(self) -> bool:
        return (self.data_dir / "data").is_dir()

    def resolve_train_images_dir(self) -> Path:
        # Support both flat ./data/<id>.jpg and nested <data_dir>/data/<id>.jpg
        nested = self.data_dir / "data"
        if nested.is_dir():
            return nested
        return self.data_dir

    def resolve_labels_csv(self) -> Optional[Path]:
        candidates = [self.data_dir / "labels.csv"]
        if not self._has_nested_layout():
            candidates.append(self.data_dir.parent / "labels.csv")
        for path in candidates:
            if path.is_file():
                return path
        return None

    def resolve_test_csv(self) -> Optional[Path]:
        candidates = [self.data_dir / "test.csv"]
        if not self._has_nested_layout():
            candidates.append(self.data_dir.parent / "test.csv")
        for path in candidates:
            if path.is_file():
                return path
        return None

    def resolve_test_images_dir(self) -> Optional[Path]:
        candidates = [self.data_dir / "test"]
        if not self._has_nested_layout():
            candidates.append(self.data_dir.parent / "test")
        for path in candidates:
            if path.is_dir():
                return path
        return None

    def get_norm_stats(self, fold_stats=None):
        if self.norm_mode == "pretrained":
            return IMAGENET_MEAN, IMAGENET_STD
        if fold_stats and f"fold_{self.val_fold}" in fold_stats:
            entry = fold_stats[f"fold_{self.val_fold}"]
            return tuple(entry["mean"]), tuple(entry["std"])
        return IMAGENET_MEAN, IMAGENET_STD
