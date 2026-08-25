from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv3d(nn.Module):
    """Spectral convolution keeping a low-frequency corner block in each dim.

    x uses rfft, so only its non-negative frequencies exist. z and y use a full
    complex transform, where a real kernel needs the negative frequencies too.
    Keeping only [:modes] there, as an earlier version did, throws away half of
    each spectrum and leaves the operator unable to represent a real kernel. So
    four corners are stored: (+z,+y), (+z,-y), (-z,+y), (-z,-y).
    """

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
            scale * torch.randn(4, in_channels, out_channels, modes1, modes2, modes3, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D, H, W)
        b, c, d, h, w = x.shape
        x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))
        out_ft = torch.zeros(b, self.out_channels, d, h, w // 2 + 1,
                             dtype=torch.cfloat, device=x.device)

        m3 = min(self.modes3, w // 2 + 1)
        m1 = max(1, min(self.modes1, d // 2)) if d > 1 else 1
        m2 = max(1, min(self.modes2, h // 2)) if h > 1 else 1

        # the negative corner is only distinct when it does not overlap the positive one
        z_slices = [slice(0, m1)]
        if d > 1 and 2 * m1 <= d:
            z_slices.append(slice(d - m1, d))
        y_slices = [slice(0, m2)]
        if h > 1 and 2 * m2 <= h:
            y_slices.append(slice(h - m2, h))

        for zi, zs in enumerate(z_slices):
            for yi, ys in enumerate(y_slices):
                wgt = torch.view_as_complex(
                    self.weight[2 * zi + yi, :, :, :m1, :m2, :m3, :].contiguous()
                )
                out_ft[:, :, zs, ys, :m3] = torch.einsum(
                    "b i d h w, i o d h w -> b o d h w",
                    x_ft[:, :, zs, ys, :m3],
                    wgt,
                )

        return torch.fft.irfftn(out_ft, s=(d, h, w), dim=(-3, -2, -1))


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
                 modes1: int = 12, modes2: int = 12, modes3: int = 12,
                 proj_width: int = 128):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.width = width
        self.depth = depth
        self.modes = (modes1, modes2, modes3)

        self.lift = nn.Conv3d(in_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList([FNOBlock3d(width, self.modes) for _ in range(depth)])
        # two-layer head, as in the reference FNO. a single 1x1 conv underfits the readout
        self.project = nn.Sequential(
            nn.Conv3d(width, proj_width, kernel_size=1),
            nn.GELU(),
            nn.Conv3d(proj_width, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        for block in self.blocks:
            x = block(x)
        return self.project(x)

    def config(self) -> dict:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "width": self.width,
            "depth": self.depth,
            "modes1": self.modes[0],
            "modes2": self.modes[1],
            "modes3": self.modes[2],
            "proj_width": self.project[0].out_channels,
        }
