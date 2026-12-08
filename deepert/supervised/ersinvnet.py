"""ERSInvNet (Liu et al., IEEE TGRS 2020, arXiv:1904.05265), rebuilt for the shared dataset.

From the paper:
* U-Net with 3x3 convolutions, four 2x2 max-pooling and four 2x2 transposed
  convolution stages, channels 64 -> 1024, and residual blocks at the end
  (22 3x3 convolutions in total: 18 in the U-Net, 4 in two residual blocks).
* Input: two apparent-resistivity pseudosections plus a tier feature map
  (:class:`~deepert.supervised.formats.ERSInvNetInput`).
* Loss (their eqs. 6-9): ``(sum dw * (m_hat - m)^2 + alpha * TV(m_hat)) / (H W)``,
  depth weight ``dw = (i + lambda)^(beta / 2)`` for image row ``i``, anisotropic
  L1 total variation, beta = 1, lambda = 8, alpha = 0.2.

Not specified in the paper, chosen here: batch normalization after each
convolution, row index ``i`` counted from 0 at the surface, a 1x1 output
convolution, and no output activation (targets are normalized log10 rho).

Changes for the comparison (``docs/group3_network_comparison.md``): input and
output at the dataset's 32 x 128 grid instead of 64 x 304, relative-% noise
instead of dB noise, and the dataset-level normalization instead of min-max to
[0, 1].
"""

from __future__ import annotations

import torch
from torch import nn


def _conv_bn_relu(cin: int, cout: int) -> list[nn.Module]:
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class DoubleConv(nn.Sequential):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__(*_conv_bn_relu(cin, cout), *_conv_bn_relu(cout, cout))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            *_conv_bn_relu(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.body(x))


class ERSInvNet(nn.Module):
    def __init__(self, in_channels: int = 3, base: int = 64, levels: int = 4, residual_blocks: int = 2) -> None:
        super().__init__()
        widths = [base * 2**k for k in range(levels + 1)]          # 64, 128, 256, 512, 1024
        self.encoders = nn.ModuleList([DoubleConv(in_channels, widths[0])])
        self.encoders.extend(DoubleConv(widths[k], widths[k + 1]) for k in range(levels))
        self.pool = nn.MaxPool2d(2)
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose2d(widths[k + 1], widths[k], 2, stride=2) for k in reversed(range(levels)))
        self.decoders = nn.ModuleList(DoubleConv(2 * widths[k], widths[k]) for k in reversed(range(levels)))
        self.residual = nn.Sequential(*(ResidualBlock(widths[0]) for _ in range(residual_blocks)))
        self.head = nn.Conv2d(widths[0], 1, 1)
        self.levels = levels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        factor = 2**self.levels
        if x.shape[-1] % factor or x.shape[-2] % factor:
            raise ValueError(f"input height and width must be multiples of {factor}, got {tuple(x.shape[-2:])}")
        skips = []
        for k, encoder in enumerate(self.encoders):
            x = encoder(x if k == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for upsample, decoder in zip(self.upsamplers, self.decoders):
            x = decoder(torch.cat([skips.pop(), upsample(x)], dim=1))
        return self.head(self.residual(x))


def ersinvnet_loss(pred: torch.Tensor, target: torch.Tensor, *, alpha: float = 0.2,
                   beta: float = 1.0, lam: float = 8.0) -> torch.Tensor:
    """Depth-weighted squared error plus alpha * TV, normalized by H * W, averaged over the batch."""

    height, width = pred.shape[-2:]
    rows = torch.arange(height, dtype=pred.dtype, device=pred.device)
    weight = (rows + lam) ** (beta / 2)
    value = (weight[:, None] * (pred - target) ** 2).sum(dim=(-2, -1))
    smooth = (pred[..., 1:, :] - pred[..., :-1, :]).abs().sum(dim=(-2, -1)) \
        + (pred[..., :, 1:] - pred[..., :, :-1]).abs().sum(dim=(-2, -1))
    return ((value + alpha * smooth) / (height * width)).mean()
