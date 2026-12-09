from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.layers(tensor)


class UNet(nn.Module):
    """Small grayscale U-Net that predicts a binary foreground logit mask."""

    def __init__(self, in_channels: int = 1, base_channels: int = 16) -> None:
        super().__init__()
        if in_channels != 1:
            raise ValueError("The sonar U-Net expects one grayscale input channel.")
        if base_channels < 1:
            raise ValueError("base_channels must be at least 1.")

        self.encoder1 = DoubleConv(in_channels, base_channels)
        self.encoder2 = DoubleConv(base_channels, base_channels * 2)
        self.encoder3 = DoubleConv(base_channels * 2, base_channels * 4)
        self.encoder4 = DoubleConv(base_channels * 4, base_channels * 8)
        self.bottleneck = DoubleConv(base_channels * 8, base_channels * 16)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(base_channels * 16, base_channels * 8, 2, stride=2)
        self.decode4 = DoubleConv(base_channels * 16, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.decode3 = DoubleConv(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.decode2 = DoubleConv(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.decode1 = DoubleConv(base_channels * 2, base_channels)
        self.output = nn.Conv2d(base_channels, 1, kernel_size=1)

    @staticmethod
    def _match_spatial_size(
        tensor: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        height_difference = reference.shape[-2] - tensor.shape[-2]
        width_difference = reference.shape[-1] - tensor.shape[-1]
        return F.pad(
            tensor,
            (
                width_difference // 2,
                width_difference - width_difference // 2,
                height_difference // 2,
                height_difference - height_difference // 2,
            ),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 4 or tensor.shape[1] != 1:
            raise ValueError("U-Net input must have shape (batch, 1, height, width).")

        encoder1 = self.encoder1(tensor)
        encoder2 = self.encoder2(self.pool(encoder1))
        encoder3 = self.encoder3(self.pool(encoder2))
        encoder4 = self.encoder4(self.pool(encoder3))
        bottleneck = self.bottleneck(self.pool(encoder4))

        decoder4 = self._match_spatial_size(self.up4(bottleneck), encoder4)
        decoder4 = self.decode4(torch.cat((decoder4, encoder4), dim=1))
        decoder3 = self._match_spatial_size(self.up3(decoder4), encoder3)
        decoder3 = self.decode3(torch.cat((decoder3, encoder3), dim=1))
        decoder2 = self._match_spatial_size(self.up2(decoder3), encoder2)
        decoder2 = self.decode2(torch.cat((decoder2, encoder2), dim=1))
        decoder1 = self._match_spatial_size(self.up1(decoder2), encoder1)
        decoder1 = self.decode1(torch.cat((decoder1, encoder1), dim=1))
        return self.output(decoder1)
