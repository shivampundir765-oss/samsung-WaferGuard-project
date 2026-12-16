"""CNN building blocks and Section 5.2 sizing utilities for WaferNetHybrid."""

from __future__ import annotations

import torch
import torch.nn as nn


def conv_out(w: int, k: int, s: int, p: int) -> int:
    """Exact 2D convolution spatial output size: floor((W + 2P - K) / S) + 1."""
    return (w + 2 * p - k) // s + 1


def conv_transpose_out(w: int, k: int, s: int, p: int) -> int:
    """Exact 2D transposed convolution output size: (W - 1) * S - 2P + K."""
    return (w - 1) * s - 2 * p + k


class ResidualBlock(nn.Module):
    """Two-layer residual block with optional stride-2 downsampling."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.shortcut: nn.Module
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out: torch.Tensor = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class SpatialAttention(nn.Module):
    """CBAM-style spatial attention (K=7, S=1, P=3) over channel-avg and channel-max maps."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = x.mean(dim=1, keepdim=True)
        max_map, _ = x.max(dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        out: torch.Tensor = x * attn
        return out
