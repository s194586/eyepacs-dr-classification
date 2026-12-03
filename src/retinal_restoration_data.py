"""Read-only EyePACS split, healthy texture sources, and deterministic RGB pairs."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.inpainting_dataset import retinal_field, sample_seed
from src.inpainting_experiment import PROJECT_ROOT, project_path, split_digest, validate_splits
from src.preprocessing import preprocess_crop_resize
from src.retinal_restoration_corruption import FAMILIES, MATCHED, CorruptionProfile, corrupt_fundus


IMAGE_SIZE = 512
FOV_THRESHOLD = 0.02
SPLIT_SHA256 = "b8d0d51b142696e2a802e7e01eb05970264504068037a5eb5c5a8f706f01f802"
DEFAULT_MANIFEST = PROJECT_ROOT / "results/autoencoder_v2/full_512_seed42_01/split_manifest.csv"
DEFAULT_IMAGES = PROJECT_ROOT / "data/eyepacs_raw/train"
OUTPUT_ROOT = PROJECT_ROOT / "results/retinal_restoration"
MATCHED_SEED = 42001
GENERALIZATION_SEED = 42002
CHECKPOINT_VERSION = 1
SMOKE_EYES = 2


def load_protocol(manifest: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify the frozen manifest before returning only DR0 train and all val rows."""
    labels = validate_splits(pd.read_csv(project_path(manifest), dtype={"image": str, "patient_id": str}))
    if split_digest(labels) != SPLIT_SHA256:
        raise ValueError("Manifest differs from the archived seed-42 patient split")
    train = labels.loc[labels.split.eq("train") & labels.level.eq(0)].sort_values("image")
    validation = labels.loc[labels.split.eq("val")].sort_values("image")
    if (len(train), int(validation.level.eq(0).sum()), len(validation)) != (18070, 3865, 5268):
        raise ValueError("Unexpected EyePACS split counts")
    return train.reset_index(drop=True), validation.reset_index(drop=True)


def new_run(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Run name must contain only letters, digits, underscores, and hyphens")
    if not OUTPUT_ROOT.resolve().is_relative_to(PROJECT_ROOT):
        raise ValueError("Results directory resolves outside the project")
    path = OUTPUT_ROOT / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def compute_device(name: str, amp: bool) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the current PyTorch environment")
    if amp and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("--amp requires CUDA and BF16 support")
    return device


def _rgb_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)


def _read_eye(directory: Path, image_name: str) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    rgb = preprocess_crop_resize(directory / f"{image_name}.jpeg", size=IMAGE_SIZE)
    tensor = _rgb_tensor(rgb)
    if rgb.max() <= 255 * FOV_THRESHOLD:
        return rgb, tensor, torch.zeros(rgb.shape[:2], dtype=torch.bool)
    return rgb, tensor, retinal_field(tensor, FOV_THRESHOLD)[0]


def _require_healthy_train(frame: pd.DataFrame) -> None:
    if frame.empty or not (frame.split.eq("train") & frame.level.eq(0)).all():
        raise ValueError("Training and texture donors require only DR0 training eyes")


class HealthyTextureDonors:
    def __init__(self, frame: pd.DataFrame, images: Path):
        _require_healthy_train(frame)
        self.names = tuple(frame.image)
        if len(set(self.names)) != len(self.names) or len(self.names) < 2:
            raise ValueError("Texture source requires at least two unique healthy training eyes")
        self.indices = {name: index for index, name in enumerate(self.names)}
        self.images = images

    def sample(self, rng, target_name: str) -> tuple[np.ndarray, np.ndarray]:
        excluded = self.indices.get(target_name)
        index = int(rng.integers(len(self.names) - (excluded is not None)))
        if excluded is not None and index >= excluded:
            index += 1
        rgb, _, field = _read_eye(self.images, self.names[index])
        return rgb, field.numpy()


@lru_cache(maxsize=3)
def _hog_glyphs(cell_size: int) -> np.ndarray:
    center = cell_size // 2
    radius = center - 1
    glyphs = np.zeros((9, cell_size, cell_size), dtype=np.float32)
    for bin_index, glyph in enumerate(glyphs):
        angle = np.pi * (bin_index + 0.5) / len(glyphs)
        dx = round(-radius * np.sin(angle))
        dy = round(radius * np.cos(angle))
        cv2.line(glyph, (center - dx, center - dy), (center + dx, center + dy), 1.0)
    return glyphs


def hog_visualization(rgb: np.ndarray, cell_size: int) -> torch.Tensor:
    """Render an unsigned nine-bin, magnitude-weighted HOG target on the RGB grid."""
    height, width = rgb.shape[:2]
    if cell_size not in (4, 8, 16) or height % cell_size or width % cell_size:
        raise ValueError("HOG cells must be 4, 8 or 16 pixels and divide the image")
    gray = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1, scale=0.5)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1, scale=0.5)
    magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)
    orientations = ((angle % 180) / 20).astype(int).clip(0, 8)
    grid_h, grid_w = height // cell_size, width // cell_size
    cells = (np.arange(height)[:, None] // cell_size) * grid_w + np.arange(width)[None, :] // cell_size
    hist = np.bincount((9 * cells + orientations).ravel(), weights=magnitude.ravel(), minlength=9 * grid_h * grid_w)
    hist = hist.astype(np.float32).reshape(grid_h, grid_w, 9) / cell_size**2
    rendered = np.einsum("yxb,bij->yixj", hist, _hog_glyphs(cell_size)).reshape(height, width)
    return torch.from_numpy(rendered.clip(0, 1)).unsqueeze(0)


class RestorationDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, images: Path, *, role: str, seed: int,
                 family: str = "clean", profile: CorruptionProfile = MATCHED,
                 clean_probability: float = 0, donors: HealthyTextureDonors | None = None,
                 hog: bool = False):
        if frame.empty:
            raise ValueError("Restoration dataset cannot be empty")
        if role == "train":
            _require_healthy_train(frame)
        elif role not in ("healthy_validation", "real_validation") or not frame.split.eq("val").all():
            raise ValueError("Evaluation accepts only archived validation eyes")
        if role == "healthy_validation" and not frame.level.eq(0).all():
            raise ValueError("Restoration selection and synthetic evaluation require DR0 validation eyes")
        if role == "real_validation" and (family != "clean" or hog):
            raise ValueError("Real validation uses original RGB only")
        if not 0 <= clean_probability <= 1 or family not in (*FAMILIES, "clean", "mixed"):
            raise ValueError("Invalid corruption family or clean probability")
        if family in ("fundus_texture", "mixed") and donors is None:
            raise ValueError("Texture augmentation requires a DR0 training donor pool")
        self.rows = list(frame[["image", "patient_id", "split", "level"]].itertuples(index=False, name=None))
        self.images, self.role, self.seed = images, role, seed
        self.family, self.profile, self.clean_probability = family, profile, clean_probability
        self.donors, self.hog, self.epoch = donors, hog, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch if self.role == "train" else 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        image_name, patient, split, level = self.rows[index]
        rgb, original, field = _read_eye(self.images, image_name)
        rng = np.random.default_rng(sample_seed(self.seed, image_name, self.epoch))
        family = self.family
        if family != "clean" and rng.random() < self.clean_probability:
            family = "clean"
        if family == "mixed":
            family = str(rng.choice(FAMILIES))
        donor = self.donors.sample(rng, image_name) if family == "fundus_texture" and field.any() else None
        result = corrupt_fundus(rgb, field.numpy(), family, rng, self.profile, donor)
        changed = result.mask.any()
        item = {
            "image": image_name, "patient_id": patient, "level": level, "split": split,
            "original": original, "observed": _rgb_tensor(result.corrupted) if changed else original,
            "mask": torch.from_numpy(result.mask), "field": field,
            "family": family if changed else "clean", "requested_family": family,
        }
        if self.hog:
            cell_size = int(rng.choice((4, 8, 16)))
            item.update(hog=hog_visualization(rgb, cell_size), hog_cell_size=cell_size)
        return item


def make_loader(dataset, *, batch_size: int, workers: int, cuda: bool, shuffle: bool = False, seed: int = 0):
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=cuda,
                      shuffle=shuffle, generator=torch.Generator().manual_seed(seed))
