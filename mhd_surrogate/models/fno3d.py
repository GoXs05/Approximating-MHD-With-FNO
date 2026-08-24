from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 modes1: int, modes2: int, modes3: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3

        scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, modes3, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D, H, W)
        b, c, d, h, w = x.shape
        x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))
        out_ft = torch.zeros(b, self.out_channels, d, h, w // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        m1 = min(self.modes1, d)
        m2 = min(self.modes2, h)
        m3 = min(self.modes3, w // 2 + 1)

        weight = torch.view_as_complex(self.weight[..., :m1, :m2, :m3, :])
        out_ft[:, :, :m1, :m2, :m3] = torch.einsum(
            "b i d h w, i o d h w -> b o d h w",
            x_ft[:, :, :m1, :m2, :m3],
            weight,
        )

        x = torch.fft.irfftn(out_ft, s=(d, h, w), dim=(-3, -2, -1))
        return x


class FNOBlock3d(nn.Module):
    def __init__(self, width: int, modes: Tuple[int, int, int]):
        super().__init__()
        self.spectral = SpectralConv3d(width, width, *modes)
        self.pointwise = nn.Conv3d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.spectral(x)
        x2 = self.pointwise(x)
        return F.gelu(x1 + x2)


class FNO3d(nn.Module):
    def __init__(self, in_channels: int = 8, out_channels: int = 8,
                 width: int = 64, depth: int = 4,
                 modes1: int = 12, modes2: int = 12, modes3: int = 12):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.width = width
        self.depth = depth
        self.modes = (modes1, modes2, modes3)

        self.lift = nn.Conv3d(in_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList([FNOBlock3d(width, self.modes) for _ in range(depth)])
        self.project = nn.Conv3d(width, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        for block in self.blocks:
            x = block(x)
        return self.project(x)
