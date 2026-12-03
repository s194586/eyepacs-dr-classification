"""Frozen DINO spatial features on the original EyePACS crop_resize geometry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import shutil
import urllib.error
import urllib.request

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.autoencoder_dataset import AutoencoderEyePACSDataset
from src.inpainting_dataset import retinal_field
from src.pretrained_patch_anomaly import verify_manifest


@dataclass(frozen=True)
class EncoderSpec:
    repo: str
    revision: str
    model_type: str
    patch_size: int
    license: str
    config_blob: str
    processor_blob: str
    weights_sha256: str


ENCODERS = {
    "dinov3": EncoderSpec(
        "facebook/dinov3-vits16-pretrain-lvd1689m", "114c1379950215c8b35dfcd4e90a5c251dde0d32",
        "dinov3_vit", 16, "DINOv3 License", "fdff48569812f3cbadf253762565c4ce9dacddac",
        "0126173c1ab7b75bbd9102e37de8a56ffe0a012b",
        "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d",
    ),
    "dinov2-registers": EncoderSpec(
        "facebook/dinov2-with-registers-small", "0d9846e56b43a21fa46d7f3f5070f0506a5795a9",
        "dinov2_with_registers", 14, "Apache-2.0", "666c3e636d86d379ce67d669354a0e5d43212c7f",
        "ff5b47c2edcd1d3556d63c01a65d93b58b9efce1",
        "78e7f952c5af83cf6da38f08ff52b062bbe00c1adf39c4c7e0361969f27abae7",
    ),
}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
RESOLUTIONS = (512, 768, 1024)
REPRESENTATIONS = ("intermediate", "final", "combined")
INTERMEDIATE_BLOCK = 6  # One-based: Transformers hidden_states[0] is the input.
FINAL_BLOCK = 12
REGISTERS = 4
WIDTH = 384
PATCHES_PER_REFERENCE = 32
SNAPSHOT_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def git_blob(path: Path) -> str:
    payload = path.read_bytes()
    return hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()


def verify_snapshot(spec: EncoderSpec, directory: Path) -> None:
    config, preprocessing, weights = (directory / name for name in SNAPSHOT_FILES)
    if not all(path.is_file() for path in (config, preprocessing, weights)):
        raise FileNotFoundError(f"Expected the official {spec.repo}@{spec.revision} snapshot in {directory}")
    if git_blob(config) != spec.config_blob or git_blob(preprocessing) != spec.processor_blob:
        raise ValueError("Config or processor does not match the pinned official snapshot")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec.weights_sha256:
            raise ValueError("Safetensors SHA-256 does not match the pinned official checkpoint")
    processor = json.loads(preprocessing.read_text(encoding="utf-8"))
    if tuple(processor["image_mean"]) != MEAN or tuple(processor["image_std"]) != STD:
        raise ValueError("The snapshot's pixel normalization differs from the implemented contract")


def download_snapshot(spec: EncoderSpec, directory: Path) -> None:
    from huggingface_hub import get_token

    token = get_token() if spec.model_type == "dinov3_vit" else None
    if spec.model_type == "dinov3_vit" and not token:
        raise PermissionError(f"{spec.repo} requires approved Hugging Face access and an authenticated token")
    directory.mkdir(parents=True, exist_ok=False)
    for name in SNAPSHOT_FILES:
        url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{name}"
        request = urllib.request.Request(url)
        if token:
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=120) as src, (directory / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise PermissionError(f"Access denied for {spec.repo}@{spec.revision} ({error.code})") from None
            raise
    verify_snapshot(spec, directory)


def load_encoder(spec: EncoderSpec, weights: Path, device: torch.device) -> FrozenDINOPatches:
    verify_snapshot(spec, weights)
    from transformers import AutoModel

    backbone, state = AutoModel.from_pretrained(
        weights, use_safetensors=True, local_files_only=True, trust_remote_code=False,
        output_loading_info=True, attn_implementation="sdpa",
    )
    if any(state.get(name) for name in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")):
        raise ValueError(f"The checkpoint did not load exactly into the feature backbone: {state}")
    config = backbone.config
    if (config.model_type, config.patch_size, config.num_hidden_layers, config.hidden_size,
            config.num_register_tokens) != (spec.model_type, spec.patch_size, FINAL_BLOCK, WIDTH, REGISTERS):
        raise ValueError("Unexpected model architecture in official snapshot")
    return FrozenDINOPatches(backbone, spec).to(device).requires_grad_(False).eval()


def tokens_to_grid(tokens: torch.Tensor, grid: tuple[int, int], registers: int) -> torch.Tensor:
    """Split out CLS/register tokens and recover the row-major Conv2d patch grid."""
    height, width = grid
    prefix = 1 + registers
    if tokens.ndim != 3 or registers < 0 or min(grid) < 1 or tokens.shape[1] != prefix + height * width:
        raise ValueError(f"Unexpected token sequence for patch grid {grid} with {registers} registers")
    return tokens[:, prefix:].transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], height, width)


class FrozenDINOPatches(nn.Module):
    def __init__(self, backbone: nn.Module, spec: EncoderSpec):
        super().__init__()
        self.backbone = backbone
        self.spec = spec
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()

    @torch.inference_mode()
    def forward(self, rgb: torch.Tensor, representations: tuple[str, ...]):
        patch = self.spec.patch_size
        if rgb.ndim != 4 or rgb.shape[1] != 3 or any(size % patch for size in rgb.shape[-2:]):
            raise ValueError("Expected patch-aligned BCHW RGB input")
        if not representations or set(representations) - set(REPRESENTATIONS):
            raise ValueError("Unknown or empty feature representation")
        grid = tuple(size // patch for size in rgb.shape[-2:])
        need_intermediate = "intermediate" in representations or "combined" in representations
        outputs = self.backbone(
            pixel_values=(rgb - self.mean) / self.std,
            output_hidden_states=need_intermediate, return_dict=True,
        )
        registers = self.backbone.config.num_register_tokens
        final = tokens_to_grid(outputs.last_hidden_state, grid, registers)
        features = {}
        if need_intermediate:
            if outputs.hidden_states is None or len(outputs.hidden_states) != FINAL_BLOCK + 1:
                raise ValueError("Expected embeddings followed by hidden states for 12 transformer blocks")
            norm = self.backbone.norm if self.spec.model_type == "dinov3_vit" else self.backbone.layernorm
            intermediate = tokens_to_grid(norm(outputs.hidden_states[INTERMEDIATE_BLOCK]), grid, registers)
            features["intermediate"] = intermediate
            if "combined" in representations:
                features["combined"] = torch.cat((intermediate, final), dim=1)
        features["final"] = final
        return {name: features[name].float() for name in representations}, outputs.last_hidden_state[:, 0].float()


def prepare_patch_grid(rgb: torch.Tensor, fov: torch.Tensor, patch: int):
    """Pad only bottom and right; retain patches entirely inside the retinal field."""
    if rgb.ndim != 4 or rgb.shape[1] != 3 or fov.shape != (rgb.shape[0], 1, *rgb.shape[-2:]) or patch < 1:
        raise ValueError("Expected RGB BCHW and matching retinal B1HW masks")
    h, w = rgb.shape[-2:]
    pad = (0, -w % patch, 0, -h % patch)
    rgb = F.pad(rgb, pad)
    padded_fov = F.pad(fov.bool(), pad)
    eligible = F.avg_pool2d(padded_fov.float(), patch, stride=patch)[:, 0].eq(1)
    return rgb, eligible


def render_patch_heatmap(distances: torch.Tensor, fov: torch.Tensor, patch: int) -> torch.Tensor:
    """Interpolate cell centers, masking pixels with no eligible patch support."""
    size = tuple(dim * patch for dim in distances.shape)
    valid = distances.isfinite()
    interpolate = lambda values: F.interpolate(values[None, None], size=size, mode="bilinear",
                                                align_corners=False)[0, 0]
    weights = interpolate(valid.float())
    values = interpolate(distances.masked_fill(~valid, 0)) / weights.clamp_min(1e-8)
    valid_pixels = valid.repeat_interleave(patch, dim=0).repeat_interleave(patch, dim=1)
    h, w = fov.shape
    return values[:h, :w].masked_fill(~(valid_pixels[:h, :w] & fov.bool()), torch.nan)


def sample_positions(eligible: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    if eligible.ndim != 2:
        raise ValueError("Expected one spatial mask per reference eye")
    ids = torch.nonzero(eligible.flatten(), as_tuple=True)[0]
    if len(ids) < PATCHES_PER_REFERENCE:
        raise ValueError(f"A healthy reference has only {len(ids)} eligible patches; require 32")
    picked = rng.choice(len(ids), size=PATCHES_PER_REFERENCE, replace=False)
    return ids[torch.as_tensor(picked, device=ids.device)]


def extract_positions(feature: torch.Tensor, positions: torch.Tensor) -> np.ndarray:
    return feature.flatten(1).index_select(1, positions).T.contiguous().cpu().numpy()


def validate_cohorts(canonical, reference, validation):
    reference = verify_manifest(reference, canonical, "train")
    validation = verify_manifest(validation, canonical, "val")
    if set(reference.patient_id) & set(validation.patient_id):
        raise ValueError("Reference and validation patients overlap")
    return reference, validation


class DINORetinalDataset(AutoencoderEyePACSDataset):
    def __init__(self, manifest, images_dir, resolution, mask_threshold):
        super().__init__(manifest, images_dir, preprocessing="crop_resize", image_size=resolution)
        self.mask_threshold = mask_threshold

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["valid_mask"] = retinal_field(item["image"], self.mask_threshold)
        return item
