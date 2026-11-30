"""
SonarAutoencoder – convolutional autoencoder for side-scan sonar imagery.

Architecture (confirmed exactly from the saved checkpoint state_dict keys)
--------------------------------------------------------------------------
Input  : (B, 1, 128, 128)  – grayscale normalised to [0, 1]

Encoder: four (Conv2d 3×3 + MaxPool2d 2×2) stages, NO BatchNorm, NO ReLU in Sequential
         (activations are applied in forward() via F.relu, or absent)
         Checkpoint keys: encoder.0, encoder.1(MaxPool, no weights),
                          encoder.2, encoder.3(MaxPool, no weights),
                          encoder.4, encoder.5(MaxPool, no weights),
                          encoder.6, encoder.7(MaxPool, no weights)
         channels : 1 → 16 → 32 → 64 → 128
         spatial  : 128 → 64 → 32 → 16 → 8

Bottleneck: (B, 128, 8, 8) – latent spatial map

Decoder: four ConvTranspose2d 4×4/stride=2/padding=1 stages + ReLU, last: Sigmoid
         Checkpoint keys: decoder.0, decoder.1(ReLU, no weights),
                          decoder.2, decoder.3(ReLU, no weights),
                          decoder.4, decoder.5(ReLU, no weights),
                          decoder.6, decoder.7(Sigmoid, no weights)
         channels : 128 → 64 → 32 → 16 → 1
         spatial  : 8 → 16 → 32 → 64 → 128

Output : (B, 1, 128, 128)  – reconstruction in [0, 1] via Sigmoid
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SonarAutoencoder(nn.Module):
    """Convolutional autoencoder for 128 × 128 grayscale sonar images.

    Architecture confirmed by inspecting the saved checkpoint state_dict:
    - Encoder: 4 × (Conv2d 3×3 → MaxPool2d 2×2)  [no BatchNorm, no explicit ReLU in Sequential]
    - Decoder: 3 × (ConvTranspose2d 4×4/s2 → ReLU) + ConvTranspose2d 4×4/s2 → Sigmoid

    The encoder Sequential indices align with checkpoint keys:
      encoder.0 = Conv(1→16),  encoder.1 = MaxPool (no weights)
      encoder.2 = Conv(16→32), encoder.3 = MaxPool (no weights)
      encoder.4 = Conv(32→64), encoder.5 = MaxPool (no weights)
      encoder.6 = Conv(64→128),encoder.7 = MaxPool (no weights)

    The decoder Sequential indices align with checkpoint keys:
      decoder.0 = ConvT(128→64), decoder.1 = ReLU (no weights)
      decoder.2 = ConvT(64→32),  decoder.3 = ReLU (no weights)
      decoder.4 = ConvT(32→16),  decoder.5 = ReLU (no weights)
      decoder.6 = ConvT(16→1),   decoder.7 = Sigmoid (no weights)
    """

    def __init__(self) -> None:
        super().__init__()

        # ------------------------------------------------------------------ #
        # Encoder  (indices align with checkpoint: encoder.0, .2, .4, .6)    #
        # ------------------------------------------------------------------ #
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),    # encoder.0
            nn.MaxPool2d(kernel_size=2, stride=2),                   # encoder.1

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),   # encoder.2
            nn.MaxPool2d(kernel_size=2, stride=2),                   # encoder.3

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),   # encoder.4
            nn.MaxPool2d(kernel_size=2, stride=2),                   # encoder.5

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),  # encoder.6
            nn.MaxPool2d(kernel_size=2, stride=2),                   # encoder.7
        )

        # ------------------------------------------------------------------ #
        # Decoder  (indices align with checkpoint: decoder.0, .2, .4, .6)    #
        # ------------------------------------------------------------------ #
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # decoder.0
            nn.ReLU(inplace=True),                                             # decoder.1

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # decoder.2
            nn.ReLU(inplace=True),                                             # decoder.3

            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),   # decoder.4
            nn.ReLU(inplace=True),                                             # decoder.5

            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),    # decoder.6
            nn.Sigmoid(),                                                      # decoder.7
        )

    # ---------------------------------------------------------------------- #

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the bottleneck representation of *x*."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct from a bottleneck tensor *z*."""
        return self.decoder(z)
