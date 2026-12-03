"""Three-stage masked-context baseline, inspired by (not reproducing) Lesion2Void."""

from __future__ import annotations

import torch
from torch import nn

from src.autoencoder_model import DownsampleBlock, UpsampleBlock


class InpaintingAutoencoder(nn.Module):
    """RGB plus hidden-region indicator -> RGB; no encoder-decoder shortcuts.

    At 512: 4x512x512 -> 32x256x256 -> 64x128x128 -> 128x64x64.
    The spatial latent preserves context; the information barrier is masking,
    rather than a claim that this relatively large latent enforces normality.
    """

    downsampling_factor = 8

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        if base_channels <= 0:
            raise ValueError("base_channels must be positive")
        c = base_channels
        self.encoder = nn.Sequential(
            DownsampleBlock(4, c), DownsampleBlock(c, 2*c),
            DownsampleBlock(2*c, 4*c),
        )
        self.decoder = nn.Sequential(
            UpsampleBlock(4*c, 2*c), UpsampleBlock(2*c, c),
            UpsampleBlock(c, c), nn.Conv2d(c, 3, 3, padding=1), nn.Sigmoid(),
        )

    def _validate_spatial_shape(self, inputs: torch.Tensor) -> None:
        if inputs.ndim != 4 or inputs.shape[1] != 4:
            raise ValueError("Expected BCHW with four channels (masked RGB + mask)")
        if any(s % 8 for s in inputs.shape[-2:]):
            raise ValueError("Spatial dimensions must be divisible by 8")

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        self._validate_spatial_shape(inputs)
        return self.encoder(inputs)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(inputs))
