"""RGB reconstruction backbones and objectives for the restoration experiments."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelSpec:
    baseline: str
    base_channels: int = 16
    skip_strength: float = 0.0
    hog: bool = False

    def __post_init__(self):
        if self.baseline not in ("wdmt", "restoration") or self.base_channels < 1:
            raise ValueError("Choose wdmt or restoration with a positive base width")
        if not 0 <= self.skip_strength <= 1:
            raise ValueError("Skip strength must be between 0 and 1")
        if (self.baseline == "wdmt" and self.skip_strength) or (self.baseline == "restoration" and self.hog):
            raise ValueError("HOG is a WDMT option and fixed-strength skips are a restoration option")


def wdmt_alpha(epoch: int) -> float:
    """Weight for a zero-based epoch. The 21st epoch is the first unskipped one."""
    return max(0, 20 - epoch) / 20


def wdmt_blend(decoded: torch.Tensor, encoded: torch.Tensor | None, alpha: float) -> torch.Tensor:
    mixed = alpha * encoded + (1 - alpha) * decoded if alpha else decoded
    return torch.cat((mixed, decoded.detach()), dim=1)


def conv_block(in_channels: int, mid_channels: int, out_channels: int, batch_norm: bool) -> nn.Sequential:
    def norm(channels):
        return nn.BatchNorm2d(channels) if batch_norm else nn.GroupNorm(gcd(8, channels), channels)

    return nn.Sequential(
        nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
        norm(mid_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(mid_channels, out_channels, 3, padding=1, bias=False),
        norm(out_channels),
        nn.ReLU(inplace=True),
    )


class RetinalRestorationAutoencoder(nn.Module):
    """Encode observed RGB and decode a same-size RGB restoration."""

    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        self.wdmt = spec.baseline == "wdmt"
        width = spec.base_channels
        widths = [width, 2 * width, 4 * width, 8 * width, 8 * width]
        self.encoder = nn.ModuleList(
            conv_block(previous, channels, channels, self.wdmt)
            for previous, channels in zip([3, *widths[:-1]], widths)
        )
        decoder_widths = [8 * width, 4 * width, 2 * width, width, width]
        self.decoder = nn.ModuleList(
            conv_block(previous * (2 if self.wdmt else 1), previous, channels, self.wdmt)
            for previous, channels in zip(decoder_widths, decoder_widths[1:])
        )
        kernel = 1 if self.wdmt else 3
        self.rgb_head = nn.Conv2d(width, 3, kernel, padding=kernel // 2)
        self.hog_head = nn.Conv2d(width, 1, 1) if spec.hog else None

    def _decode(self, rgb: torch.Tensor, alpha: float) -> torch.Tensor:
        if rgb.ndim != 4 or rgb.shape[1] != 3 or min(rgb.shape[-2:]) < 16:
            raise ValueError("Expected B×3×H×W RGB with both spatial dimensions at least 16")
        if not 0 <= alpha <= 1 or (alpha and not self.wdmt):
            raise ValueError("Scheduled alpha must be in [0, 1] and is only used by WDMT")

        shapes, skips = [], {}
        x = rgb
        for level, block in enumerate(self.encoder):
            x = block(F.max_pool2d(x, 2) if level else x)
            shapes.append(x.shape[-2:])
            if level < 4 and (alpha or (self.spec.skip_strength and level in (2, 3))):
                skips[level] = x

        for level, block in zip(range(3, -1, -1), self.decoder):
            x = F.interpolate(x, size=shapes[level], mode="bilinear", align_corners=self.wdmt)
            if self.wdmt:
                x = wdmt_blend(x, skips.get(level), alpha)
            elif level in skips:
                x = x + self.spec.skip_strength * skips[level]
            x = block(x)
        return x

    def forward(self, rgb: torch.Tensor, *, alpha: float = 0.0) -> torch.Tensor:
        return self.rgb_head(self._decode(rgb, alpha)).sigmoid()

    def forward_with_hog(self, rgb: torch.Tensor, *, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
        if self.hog_head is None:
            raise ValueError("This model has no HOG head")
        decoded = self._decode(rgb, alpha)
        return self.rgb_head(decoded).sigmoid(), self.hog_head(decoded)


def ssim_discrepancy(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Return 1 minus local RGB SSIM, averaged over channels, in FP32 (BHW)."""
    if first.shape != second.shape or first.ndim != 4 or first.shape[1] != 3:
        raise ValueError("SSIM requires equally shaped BCHW RGB tensors")
    with torch.autocast(device_type=first.device.type, enabled=False):
        x, y = first.float(), second.float()
        offsets = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
        weights = (-offsets.square() / (2 * 1.5**2)).exp()
        kernel = (weights / weights.sum()).view(1, 1, 1, -1).repeat(15, 1, 1, 1)
        moments = torch.cat((x, y, x.square(), y.square(), x * y), dim=1)
        moments = F.conv2d(moments, kernel, padding=(0, 5), groups=15)
        moments = F.conv2d(moments, kernel.transpose(-1, -2), padding=(5, 0), groups=15)
        mx, my, exx, eyy, exy = moments.chunk(5, dim=1)
        vx = (exx - mx.square()).clamp_min(0)
        vy = (eyy - my.square()).clamp_min(0)
        covariance = exy - mx * my
        luminance = (2 * mx * my + 0.01**2) / (mx.square() + my.square() + 0.01**2)
        structure = (2 * covariance + 0.03**2) / (vx + vy + 0.03**2)
        return 1 - (luminance * structure).clamp(-1, 1).mean(dim=1)


def squared_error(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (reconstruction.float() - target.float()).square().mean(dim=1)


def region_mean(values: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    return (values * region).sum(dim=(-2, -1)) / region.sum(dim=(-2, -1)).clamp_min(1)


def fidelity_region(field: torch.Tensor) -> torch.Tensor:
    """Keep empty-FOV eyes in the protocol and measure their full-frame fidelity."""
    return field | ~field.any(dim=(-2, -1), keepdim=True)


def balanced_region_mean(values: torch.Tensor, mask: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
    affected = mask & field
    unaffected = ~mask & field
    present = affected.any(dim=(-2, -1)).int() + unaffected.any(dim=(-2, -1)).int()
    return (region_mean(values, affected) + region_mean(values, unaffected)) / present.clamp_min(1)


def restoration_loss(reconstruction, target, mask, field, *, region_balanced: bool) -> torch.Tensor:
    per_pixel = squared_error(reconstruction, target) + ssim_discrepancy(reconstruction, target)
    field = fidelity_region(field)
    if region_balanced:
        return balanced_region_mean(per_pixel, mask, field).mean()
    return region_mean(per_pixel, field).mean()
