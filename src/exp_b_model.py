"""
Experiment B model: deeper CNN autoencoder with a 128-unit linear bottleneck.

Encoder: 4 convolutional stages (1→16→32→64→128, stride 2)
         followed by a Linear layer to 128-dim bottleneck.
Decoder: Linear from 128 back to spatial, then 4 transposed-conv stages.

Bottleneck size: 128 << 25040 input elements (40 × 626).
Baseline bottleneck was 64 × 5 × 79 = 25280 ≈ input size.

Input shape: (B, 1, 40, 626)
"""

import torch
import torch.nn as nn


class DeepBottleneckAutoencoder(nn.Module):
    """4-stage CNN autoencoder with 128-dim linear bottleneck."""

    # fixed spatial size after 4 stride-2 conv layers on (1, 40, 626)
    # 40  -> 20 -> 10 -> 5 -> 3  (ceiling division each step)
    # 626 -> 313 -> 157 -> 79 -> 40
    _SPATIAL_H = 3
    _SPATIAL_W = 40
    _SPATIAL_C = 128
    BOTTLENECK_DIM = 128

    def __init__(self):
        super().__init__()

        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1,   16,  3, stride=2, padding=1), nn.BatchNorm2d(16),  nn.ReLU(),
            nn.Conv2d(16,  32,  3, stride=2, padding=1), nn.BatchNorm2d(32),  nn.ReLU(),
            nn.Conv2d(32,  64,  3, stride=2, padding=1), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.Conv2d(64,  128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        )

        flat_dim = self._SPATIAL_C * self._SPATIAL_H * self._SPATIAL_W  # 128*3*40 = 15360
        self.encoder_fc = nn.Linear(flat_dim, self.BOTTLENECK_DIM)

        self.decoder_fc = nn.Linear(self.BOTTLENECK_DIM, flat_dim)

        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64,  3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(64),  nn.ReLU(),
            nn.ConvTranspose2d(64,  32,  3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(32),  nn.ReLU(),
            nn.ConvTranspose2d(32,  16,  3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(16),  nn.ReLU(),
            nn.ConvTranspose2d(16,  1,   3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, x):
        # x: (B, 1, 40, 626)
        h = self.encoder_conv(x)                         # (B, 128, H', W')
        b, c, h2, w2 = h.shape
        h_flat = h.view(b, -1)                           # (B, C*H'*W')
        z = self.encoder_fc(h_flat)                      # (B, 128)

        h_dec = self.decoder_fc(z)                       # (B, C*H'*W')
        h_dec = h_dec.view(b, c, h2, w2)                 # (B, 128, H', W')
        out = self.decoder_conv(h_dec)                   # (B, 1, H_out, W_out)

        # crop to input spatial size
        return out[:, :, :x.shape[2], :x.shape[3]]


if __name__ == "__main__":
    model = DeepBottleneckAutoencoder()
    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", total_params)
    x = torch.randn(2, 1, 40, 626)
    y = model(x)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)
    assert y.shape == x.shape, "Output shape mismatch!"
    print("Shape check passed.")

    # Encoder spatial dims after 4 stride-2 convolutions
    import math
    h, w = 40, 626
    for _ in range(4):
        h = math.ceil(h / 2)
        w = math.ceil(w / 2)
    print(f"Bottleneck spatial: {h} x {w}")
    print(f"Bottleneck: 128 x {h} x {w} -> fc -> {DeepBottleneckAutoencoder.BOTTLENECK_DIM}")
