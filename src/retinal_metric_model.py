"""V3 encoder weights and the 256-dimensional supervised V4 embedding."""

from __future__ import annotations

from math import ceil

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src.inpainting_experiment import project_path, sha256_file
from src.retinal_restoration_model import conv_block


WIDTHS = (32, 64, 128, 256, 256)
ENCODER_PARAMETERS = (10208, 55552, 221696, 885760, 1180672)
TAPS = (2, 4)
EMBEDDING_DIM = 256
HEAD_PARAMETERS = 526080


class V3Encoder(nn.Module):
    """The original V3 encoder with separable frozen and trainable stages."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(conv_block(incoming, width, width, False)
                                    for incoming, width in zip((3, *WIDTHS[:-1]), WIDTHS))
        self.freeze(5)

    def freeze(self, blocks):
        if not 0 <= blocks <= len(self.blocks):
            raise ValueError("Invalid frozen-block count")
        self.frozen_blocks = blocks
        for index, block in enumerate(self.blocks):
            block.requires_grad_(index >= blocks)

    def forward(self, rgb, *, capture_all=False, checkpoint_blocks=False):
        features = []
        x = rgb
        for index, block in enumerate(self.blocks):
            use_grad = torch.is_grad_enabled() and index >= self.frozen_blocks
            with torch.set_grad_enabled(use_grad):
                x = F.max_pool2d(x, 2) if index else x
                x = checkpoint(block, x, use_reentrant=False) if use_grad and checkpoint_blocks else block(x)
            if capture_all or index in TAPS:
                features.append(x)
        return features


def load_v3_encoder(path, expected_sha256):
    path = project_path(path)
    if sha256_file(path) != expected_sha256:
        raise ValueError("The V3 checkpoint hash does not match the pinned original")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    expected_spec = {"baseline": "restoration", "base_channels": 32, "skip_strength": 0.0, "hog": False}
    if (saved["version"] != 1 or saved["epoch"] != 28 or saved["alpha"] != 0
            or saved["run"]["scope"] != "full" or saved["run"]["image_size"] != 512
            or saved["run"]["model_spec"] != expected_spec):
        raise ValueError("Expected the selected width-32, no-skip RGB V3 checkpoint")
    encoder = V3Encoder()
    weights = {name.removeprefix("encoder."): value for name, value in saved["model_state"].items()
               if name.startswith("encoder.")}
    encoder.blocks.load_state_dict(weights, strict=True)
    if not all(torch.equal(value, encoder.blocks.state_dict()[name]) for name, value in weights.items()):
        raise RuntimeError("The loaded encoder differs from the original V3 parameter tensors")
    return encoder


def masked_scale_pool(features, field, fraction=0.01, coverage=0.5):
    """Per-channel mean and mean of the largest fraction over valid locations."""
    batch, _, height, width = features.shape
    valid = F.adaptive_avg_pool2d(field[:, None].float(), (height, width)).flatten(2).ge(coverage)
    valid = valid | ~valid.any(dim=2, keepdim=True)
    valid_count = valid.sum(dim=2)
    spatial = features.flatten(2).float()
    mean = spatial.masked_fill(~valid, 0).sum(dim=2) / valid_count
    limit = ceil(height * width * fraction)
    count = (valid_count.double() * fraction).ceil().to(torch.long).clamp_min(1)
    tail = spatial.masked_fill(~valid, -torch.inf).topk(limit, dim=2, sorted=True).values
    included = torch.arange(limit, device=features.device)[None, None, :] < count[:, :, None]
    top_mean = tail.masked_fill(~included, 0).sum(dim=2) / count
    return torch.cat((mean, top_mean), dim=1).reshape(batch, -1)


def pooled_descriptor(features, field, cfg):
    return torch.cat([masked_scale_pool(scale, field, cfg["pool_fraction"], cfg["mask_coverage"])
                      for scale in features], dim=1)


class RetinalMetricModel(nn.Module):
    def __init__(self, encoder, cfg, classifier=False):
        super().__init__()
        self.encoder = encoder
        self.cfg = cfg
        self.projection = nn.Sequential(
            nn.Linear(768, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, EMBEDDING_DIM),
        )
        self.classifier = nn.Linear(EMBEDDING_DIM, 5) if classifier else None

    def descriptor(self, rgb, field, *, checkpoint_blocks=False):
        with torch.autocast(device_type=rgb.device.type, dtype=torch.bfloat16, enabled=rgb.is_cuda):
            maps = self.encoder(rgb, checkpoint_blocks=checkpoint_blocks)
        return pooled_descriptor(maps, field, self.cfg)

    def embed(self, descriptor):
        vectors = self.projection(descriptor)
        return F.normalize(vectors.float(), dim=1, eps=1e-8), vectors.float()
