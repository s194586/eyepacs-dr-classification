"""Convolutional autoencoder used for retinal anomaly detection."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    """Return the largest practical GroupNorm group count for ``channels``."""
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class DownsampleBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = F.interpolate(
            inputs,
            scale_factor=2.0,
            mode="bilinear",
            align_corners=False,
        )
        return self.convolutions(outputs)


class ConvolutionalAutoencoder(nn.Module):
    """Lightweight fully convolutional autoencoder without skip connections.

    Four encoder stages reduce each spatial dimension by a factor of 16. The
    decoder mirrors that reduction with interpolation followed by convolution.
    The default model therefore maps 256x256 inputs to 16x16 latent maps and
    512x512 inputs to 32x32 latent maps.
    """

    downsampling_factor = 16

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        latent_channels: int = 256,
    ) -> None:
        super().__init__()
        if base_channels <= 0 or latent_channels <= 0:
            raise ValueError("base_channels and latent_channels must be positive")

        encoder_channels = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            latent_channels,
        )

        encoder_blocks: list[nn.Module] = []
        current_channels = in_channels
        for output_channels in encoder_channels:
            encoder_blocks.append(DownsampleBlock(current_channels, output_channels))
            current_channels = output_channels
        self.encoder = nn.Sequential(*encoder_blocks)

        decoder_channels = (
            base_channels * 4,
            base_channels * 2,
            base_channels,
            base_channels,
        )
        decoder_blocks: list[nn.Module] = []
        current_channels = latent_channels
        for output_channels in decoder_channels:
            decoder_blocks.append(UpsampleBlock(current_channels, output_channels))
            current_channels = output_channels
        self.decoder = nn.Sequential(*decoder_blocks)
        self.output_layer = nn.Sequential(
            nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def _validate_spatial_shape(self, inputs: torch.Tensor) -> None:
        if inputs.ndim != 4:
            raise ValueError(
                f"Expected a BCHW input tensor, received shape {tuple(inputs.shape)}"
            )
        height, width = inputs.shape[-2:]
        if (
            height % self.downsampling_factor != 0
            or width % self.downsampling_factor != 0
        ):
            raise ValueError(
                "Input height and width must be divisible by "
                f"{self.downsampling_factor}; received {height}x{width}"
            )

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        self._validate_spatial_shape(inputs)
        return self.encoder(inputs)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.decoder(latent))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(inputs))
