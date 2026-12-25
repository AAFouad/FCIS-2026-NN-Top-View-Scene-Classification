import importlib.util
import math
import random

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter

from .config import IMAGENET_MEAN, IMAGENET_STD


def has_albumentations():
    return (
        importlib.util.find_spec("albumentations") is not None
        and importlib.util.find_spec("cv2") is not None
    )


def get_backend(backend="auto"):
    if backend == "auto":
        return "albumentations" if has_albumentations() else "native"
    if backend == "albumentations" and not has_albumentations():
        raise ImportError("albumentations and opencv-python are not installed. Use backend='auto' or install them.")
    return backend


# ---- Albumentations backend (used automatically on Kaggle/Colab) ----

class AlbumentationsTransform:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def __call__(self, image):
        out = self.pipeline(image=image)["image"]
        if isinstance(out, torch.Tensor):
            return out.float()
        return torch.from_numpy(np.ascontiguousarray(out.transpose(2, 0, 1))).float()


def _make_rrc(A, img_size, p):
    # handle both albumentations v2 (size=...) and v1 (height/width)
    try:
        return A.RandomResizedCrop(size=(img_size, img_size), scale=(0.82, 1.0), ratio=(0.95, 1.05), p=p)
    except TypeError:
        return A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.82, 1.0), ratio=(0.95, 1.05), p=p)


def _make_coarse_dropout(A, img_size, p):
    min_h = max(6, int(img_size * 0.04))
    max_h = max(12, int(img_size * 0.10))
    try:
        return A.CoarseDropout(
            num_holes_range=(1, 5),
            hole_height_range=(min_h, max_h),
            hole_width_range=(min_h, max_h),
            fill=0,
            p=p,
        )
    except TypeError:
        return A.CoarseDropout(
            max_holes=5,
            min_holes=1,
            max_height=max_h,
            max_width=max_h,
            min_height=min_h,
            min_width=min_h,
            fill_value=0,
            p=p,
        )


def _build_albumentations(split, img_size, mean, std, aug_level):
    import albumentations as A
    import cv2
    from albumentations.pytorch import ToTensorV2

    if split != "train" or aug_level == "none":
        return AlbumentationsTransform(
            A.Compose([
                A.Resize(img_size, img_size, interpolation=cv2.INTER_AREA),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ])
        )

    # top-view images have full 360 symmetry, so flips and 90-deg rotations are always safe
    ops = [
        A.Resize(img_size, img_size, interpolation=cv2.INTER_AREA),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
    ]

    if aug_level in ("medium", "strong"):
        scale_rng = (0.90, 1.10) if aug_level == "medium" else (0.86, 1.14)
        try:
            affine = A.Affine(
                scale=scale_rng,
                translate_percent=(-0.05, 0.05),
                rotate=(-45, 45),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.5,
            )
        except TypeError:
            affine = A.Affine(
                scale=scale_rng,
                translate_percent=(-0.05, 0.05),
                rotate=(-45, 45),
                mode=cv2.BORDER_REFLECT_101,
                p=0.5,
            )

        ops.extend([
            affine,
            # keep crop scale >= 0.82 so we don't cut out the lone house in sparse_residential
            _make_rrc(A, img_size, p=0.25 if aug_level == "medium" else 0.35),
            # lighting, season, haze, and near-grayscale variations seen in the dataset
            A.RandomBrightnessContrast(
                brightness_limit=0.20 if aug_level == "medium" else 0.25,
                contrast_limit=0.20 if aug_level == "medium" else 0.25,
                p=0.5,
            ),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.25 if aug_level == "medium" else 0.30,
                hue=0.03,
                p=0.5,
            ),
            A.RandomGamma(gamma_limit=(85, 115), p=0.25),
            A.ToGray(p=0.05),
            # very light blur only so thin parking lot lines stay visible
            A.GaussianBlur(blur_limit=(3, 3), p=0.10),
        ])

    if aug_level == "strong":
        ops.append(_make_coarse_dropout(A, img_size, p=0.25))

    ops.extend([A.Normalize(mean=mean, std=std), ToTensorV2()])
    return AlbumentationsTransform(A.Compose(ops))


# ---- Native Pillow/NumPy fallback (runs locally without albumentations/cv2) ----

def _affine_reflect(img, angle, scale, sx, sy):
    h, w = img.shape[:2]
    pad = int(math.ceil(max(h, w) * 0.35))
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    pil_img = Image.fromarray(padded)

    cx, cy = padded.shape[1] / 2.0, padded.shape[0] / 2.0
    dx, dy = sx * w, sy * h
    rad = math.radians(-angle)
    inv_s = 1.0 / max(scale, 1e-4)

    a = inv_s * math.cos(rad)
    b = -inv_s * math.sin(rad)
    c = cx - a * (cx + dx) - b * (cy + dy)
    d = inv_s * math.sin(rad)
    e = inv_s * math.cos(rad)
    f = cy - d * (cx + dx) - e * (cy + dy)

    out = pil_img.transform(
        pil_img.size,
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(out)[pad : pad + h, pad : pad + w]


def _mild_crop(img, img_size, min_scale=0.82):
    h, w = img.shape[:2]
    frac = random.uniform(min_scale, 1.0)
    ch, cw = max(1, int(round(h * frac))), max(1, int(round(w * frac)))
    top = random.randint(0, max(0, h - ch))
    left = random.randint(0, max(0, w - cw))
    cropped = img[top : top + ch, left : left + cw]
    return np.asarray(Image.fromarray(cropped).resize((img_size, img_size), Image.Resampling.BILINEAR))


def _shift_hue(img, delta):
    hsv = np.asarray(Image.fromarray(img).convert("HSV"), dtype=np.int16)
    hsv[:, :, 0] = (hsv[:, :, 0] + int(round(delta * 255.0))) % 256
    return np.asarray(Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB"))


def _cutout(img, max_holes=5, max_frac=0.10):
    out = img.copy()
    h, w = out.shape[:2]
    min_side = max(6, int(min(h, w) * 0.04))
    max_side = max(min_side + 1, int(min(h, w) * max_frac))
    for _ in range(random.randint(1, max_holes)):
        hh = random.randint(min_side, max_side)
        hw = random.randint(min_side, max_side)
        y = random.randint(0, max(0, h - hh))
        x = random.randint(0, max(0, w - hw))
        out[y : y + hh, x : x + hw] = 0
    return out


class NativeTransform:
    def __init__(self, split, img_size, mean, std, aug_level="medium"):
        self.split = split
        self.img_size = img_size
        self.mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(3, 1, 1)
        self.aug_level = aug_level

    def __call__(self, img):
        if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
            img = np.asarray(
                Image.fromarray(img).resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
            )

        if self.split == "train" and self.aug_level != "none":
            # D4 flips & 90-deg rotations
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :, :])
            k = random.randint(0, 3)
            if k > 0:
                img = np.ascontiguousarray(np.rot90(img, k=k))

            if self.aug_level in ("medium", "strong"):
                if random.random() < 0.5:
                    s_lo, s_hi = (0.90, 1.10) if self.aug_level == "medium" else (0.86, 1.14)
                    img = _affine_reflect(
                        img,
                        angle=random.uniform(-45.0, 45.0),
                        scale=random.uniform(s_lo, s_hi),
                        sx=random.uniform(-0.05, 0.05),
                        sy=random.uniform(-0.05, 0.05),
                    )

                crop_p = 0.25 if self.aug_level == "medium" else 0.35
                if random.random() < crop_p:
                    img = _mild_crop(img, self.img_size, min_scale=0.82)

                if random.random() < 0.5:
                    lim = 0.20 if self.aug_level == "medium" else 0.25
                    pil = Image.fromarray(img)
                    pil = ImageEnhance.Brightness(pil).enhance(random.uniform(1.0 - lim, 1.0 + lim))
                    pil = ImageEnhance.Contrast(pil).enhance(random.uniform(1.0 - lim, 1.0 + lim))
                    img = np.asarray(pil)

                if random.random() < 0.5:
                    sat = 0.25 if self.aug_level == "medium" else 0.30
                    pil = Image.fromarray(img)
                    pil = ImageEnhance.Color(pil).enhance(random.uniform(1.0 - sat, 1.0 + sat))
                    img = _shift_hue(np.asarray(pil), random.uniform(-0.03, 0.03))

                if random.random() < 0.25:
                    gamma = random.uniform(0.85, 1.15)
                    f = np.clip(img.astype(np.float32) / 255.0, 0.0, 1.0)
                    img = np.clip(np.power(f, gamma) * 255.0, 0.0, 255.0).astype(np.uint8)

                if random.random() < 0.05:
                    g = np.asarray(Image.fromarray(img).convert("L"))
                    img = np.stack([g, g, g], axis=-1)

                if random.random() < 0.10:
                    img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=0.7)))

            if self.aug_level == "strong" and random.random() < 0.25:
                img = _cutout(img)

        arr = img.astype(np.float32) / 255.0
        chw = np.ascontiguousarray(arr.transpose(2, 0, 1))
        chw = (chw - self.mean) / self.std
        return torch.from_numpy(chw).float()


# ---- Public functions ----

def get_train_transforms(img_size=256, mean=IMAGENET_MEAN, std=IMAGENET_STD, aug_level="medium", backend="auto"):
    if get_backend(backend) == "albumentations":
        return _build_albumentations("train", img_size, mean, std, aug_level)
    return NativeTransform("train", img_size, mean, std, aug_level)


def get_val_transforms(img_size=256, mean=IMAGENET_MEAN, std=IMAGENET_STD, backend="auto"):
    if get_backend(backend) == "albumentations":
        return _build_albumentations("val", img_size, mean, std, "none")
    return NativeTransform("val", img_size, mean, std, "none")


def get_tta_views(images, tta_mode="d4_8"):
    # generate exact D4 rotations/flips directly on the batch tensor
    if tta_mode == "none":
        return [images]

    rots = [
        images,
        torch.rot90(images, k=1, dims=(-2, -1)),
        torch.rot90(images, k=2, dims=(-2, -1)),
        torch.rot90(images, k=3, dims=(-2, -1)),
    ]
    if tta_mode == "d4_4":
        return rots

    if tta_mode == "d4_8":
        flipped = torch.flip(images, dims=(-1,))
        f_rots = [
            flipped,
            torch.rot90(flipped, k=1, dims=(-2, -1)),
            torch.rot90(flipped, k=2, dims=(-2, -1)),
            torch.rot90(flipped, k=3, dims=(-2, -1)),
        ]
        return rots + f_rots

    raise ValueError(f"Unknown tta_mode: {tta_mode}")


def denormalize(tensor, mean, std):
    t = tensor.detach().cpu().clone()
    mean_t = torch.tensor(mean, dtype=t.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=t.dtype).view(3, 1, 1)
    img = (t * std_t + mean_t).clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
