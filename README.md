# Top-View Scene Classification

End-to-end PyTorch deep learning pipeline for aerial top-view scene classification across **11 land-use classes** (11,476 training / 1,100 test 256×256 RGB images): leak-free EDA & cross-validation splitting, domain-specific augmentations, two from-scratch CNN architectures (`StandardCNN` and an Inception-style `MultiBranchCNN`), training pipelines, and unified CLI/GUI inference with D4 test-time augmentation.

**Classes:** `baseball_field`, `beach`, `dense_residential`, `farmland`, `forest`, `harbor`, `medium_residential`, `parking_lot`, `river`, `sparse_residential`, `storage_tanks`.

## Project Structure

```text
├── gui.py                              # Tkinter desktop GUI for batch inference & top-3 preview
├── inference.py                        # Unified CLI & Python API (ScenePredictor)
├── models/
│   ├── baseline_cnn.py                 # StandardCNN (4-block Conv-BN-ReLU-MaxPool baseline)
│   └── multibranch_cnn.py              # MultiBranchCNN (Inception-style residual blocks + dual pooling)
├── preprocessing/
│   ├── config.py                       # Class labels & DataConfig (scratch vs pretrained stats)
│   ├── eda_and_split.py                # Image audit, duplicate-safe 5-fold split, fold RGB stats
│   ├── transforms.py                   # D4 augmentations, reflect-padded affine, 4x/8x TTA
│   ├── dataset.py                      # TopViewDataset, DataLoaders, Mixup/CutMix, TTA helper
│   └── visualize_aug.py                # Augmentation grid & class distribution plots
├── training/
│   ├── train_baseline_cnn.py           # Baseline StandardCNN training & TTA submission export
│   └── train_multibranch_cnn.py        # MultiBranchCNN training (AMP, warmup+cosine, Mixup cooldown)
├── tests/
│   └── verify_preprocessing_pipeline.py # Offline sanity test for preprocessing using dummy data
├── artifacts/                          # Shared folds.csv, norm_stats.json, eda_report.json & checkpoints
├── data/                               # Dataset folder (contents ignored by git)
├── output/                             # Training checkpoints, histories & submissions (ignored by git)
└── requirements.txt
```

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Place the dataset in `data/`** (only needed for EDA/training; contents are gitignored):
   ```text
   data/
   ├── data/          # training images (<image_id>.jpg)
   ├── test/          # test images (<image_id>.jpg)
   ├── labels.csv     # columns: image_id, label
   └── test.csv       # column: image_id
   ```
3. **Model checkpoints (for inference):** Train models with the scripts below or download saved checkpoints from [Google Drive](https://drive.google.com/drive/folders/1yAG9YhKaCV4k46DJNOwZL_3ZsMBXX1MB?usp=sharing) and place them inside `artifacts/`.

## Models

| Model | File | Checkpoint Name(s) | Input | Normalization | Default TTA |
|---|---|---|---|---|---|
| **StandardCNN** (4-block baseline) | `models/baseline_cnn.py` | `standard_cnn_fold0.pt` / `baseline_cnn.pt` | 256×256 | Train fold stats (`norm_stats.json`) | `d4_8` |
| **MultiBranchCNN** (Inception-style residual) | `models/multibranch_cnn.py` | `multibranch_cnn_fold0.pt` | 256×256 | Train fold stats (`norm_stats.json`) | `d4_8` |

- **`StandardCNN`**: Clean 4-stage `Conv(3×3) -> BatchNorm -> ReLU -> MaxPool` encoder (`32 → 64 → 128 → 256`) with Global Average Pooling.
- **`MultiBranchCNN`**: Keeps a lightweight 2-block stem at high resolution, then uses residual 4-branch Inception blocks (`1×1`, `1×1→3×3`, `1×1→3×3→3×3`, `3×3 MaxPool→1×1`) to capture fine details and broader scene layout simultaneously, followed by concatenated **Global Avg + Max Pooling** (`768`-d) to represent both overall density (`dense_residential`) and lone salient objects (`sparse_residential`, `storage_tanks`).

## Preprocessing & Training

1. **Verify the preprocessing pipeline offline** (no dataset needed):
   ```bash
   python tests/verify_preprocessing_pipeline.py
   ```
2. **Run EDA & generate shared 5-fold splits** (pre-generated in `artifacts/`):
   ```bash
   python -m preprocessing.eda_and_split --data-dir ./data --artifacts-dir ./artifacts
   ```
   Optionally visualize augmentations and class balance:
   ```bash
   python -m preprocessing.visualize_aug --data-dir ./data --artifacts-dir ./artifacts
   ```
3. **Train models** (saves checkpoints, metrics history, and test predictions to `./output`):
   ```bash
   python -m training.train_baseline_cnn
   python -m training.train_multibranch_cnn
   ```
   Both scripts default to `--data-dir ./data`, `--artifacts-dir ./artifacts`, and `--output-dir ./output`.

## Inference (GUI & CLI)

### Desktop GUI
Pick a checkpoint from `artifacts/` (or browse for one in `output/`), select a test image folder, preview top-3 class probabilities, and export submission CSVs:

```bash
python gui.py
# or
python inference.py --gui
```

### CLI Inference
```bash
python inference.py --model baseline_cnn.pt --input-dir ./data/test --output ./submission.csv
python inference.py --model multibranch_cnn_fold0.pt --input-dir ./data/test --tta d4_8
```

Supports `--arch` (`auto`, `baseline_cnn`, `multibranch_cnn`), `--tta` (`auto`, `none`, `d4_4`, `d4_8`), `--device` (`auto`, `cuda`, `cpu`), and automatically preserves `test.csv` row order when present.

## Key Deep Learning & Preprocessing Choices

- **No data leakage:** Near-duplicates (4 groups detected via dHash) are kept in the same fold with `StratifiedGroupKFold`, and RGB normalization stats (`norm_stats.json`) are computed strictly on training folds.
- **D4 symmetry + reflect padding:** Top-down aerial scenes have no canonical orientation, so flips, 90° rotations, and reflect-padded affine rotations preserve labels without black corner artifacts, and 8-view D4 TTA boosts inference stability.
- **Scale-preserving crops (`scale >= 0.82`) at 256×256:** Preserves lone structures in `sparse_residential` and thin markings in `parking_lot`.
- **Lighting jitter + `ToGray(p=0.05)`:** Matches seasonal/haze shifts and the ~4.7% near-grayscale samples identified during EDA (537 train / 50 test).
- **Regularization for from-scratch training:** `MultiBranchCNN` pairs AdamW (excluding BatchNorm/biases from weight decay), warmup + cosine annealing, and batch-level Mixup/CutMix with a final cooldown phase and label smoothing.
