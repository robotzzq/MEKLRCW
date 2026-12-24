import torch
import torch.nn as nn

from layers.conv import SingleConv


class CoordEncoding2d(nn.Module):
    def __init__(
        self,
        num_channels,
        height,
        width,
        sigma=1,
        norm_type="InstanceNorm",
        act_type="ReLU",
    ):
        super().__init__()
        C, H, W = num_channels, height, width
        self.sigma = sigma
        # self.sigma = nn.Parameter(torch.ones(1, 1, 1, 1), dtype=torch.float32)
        self.xs = torch.linspace(-1, 1, W).view(1, 1, 1, W).repeat(1, 1, H, 1)
        self.ys = torch.linspace(-1, 1, H).view(1, 1, H, 1).repeat(1, 1, 1, W)
        self.proj = SingleConv(2, 3, C, 1, 1, 0, norm_type=norm_type, act_type=act_type)

    def forward(self):
        rs = torch.sqrt(self.xs**2 + self.ys**2)
        rs = torch.exp(-rs / (2 * self.sigma**2))
        pos = torch.cat([self.xs, self.ys, rs], dim=1)
        return self.proj(pos)

    def to(self, *args, **kwargs):
        self = super().to(*args, **kwargs)
        self.xs = self.xs.to(*args, **kwargs)
        self.ys = self.ys.to(*args, **kwargs)
        # self.sigma = self.sigma.to(*args, **kwargs)
        return self


class CoordEncoding3d(nn.Module):
    def __init__(
        self,
        num_channels,
        depth,
        height,
        width,
        sigma=1,
        norm_type="InstanceNorm",
        act_type="ReLU",
    ):
        super().__init__()
        self.sigma = sigma
        C, D, H, W = num_channels, depth, height, width
        # self.sigma = nn.Parameter(torch.ones(1, 1, 1, 1), dtype=torch.float32)
        self.xs = torch.linspace(-1, 1, W).view(1, 1, 1, 1, W).repeat(1, 1, D, H, 1)
        self.ys = torch.linspace(-1, 1, H).view(1, 1, 1, H, 1).repeat(1, 1, D, 1, W)
        self.zs = torch.linspace(-1, 1, D).view(1, 1, D, 1, 1).repeat(1, 1, 1, H, W)
        self.proj = SingleConv(3, 4, C, 1, 1, 0, norm_type=norm_type, act_type=act_type)

    def forward(self):
        rs = torch.sqrt(self.xs**2 + self.ys**2 + self.zs**2)
        rs = torch.exp(-rs / (2 * self.sigma**2))
        pos = torch.cat([self.xs, self.ys, self.zs, rs], dim=1)
        return self.proj(pos)

    def to(self, *args, **kwargs):
        self = super().to(*args, **kwargs)
        self.xs = self.xs.to(*args, **kwargs)
        self.ys = self.ys.to(*args, **kwargs)
        self.zs = self.zs.to(*args, **kwargs)
        # self.sigma = self.sigma.to(*args, **kwargs)
        return self


class FourierEncoding2d(nn.Module):
    """
    2D Fourier / Sinusoidal Coordinate Encoding
    Input: feature map (B, C, H, W)
    Output: coordinate encoding (B, C, H, W)
    """

    def __init__(
        self,
        num_channels,
        height,
        width,
        num_freqs=4,
        norm_type="InstanceNorm",
        act_type="ReLU",
    ):
        super().__init__()
        C, H, W = num_channels, height, width
        x = torch.linspace(0, 1, W).view(1, 1, 1, W).repeat(1, 1, H, 1)  # [1, 1, H, W]
        y = torch.linspace(0, 1, H).view(1, 1, H, 1).repeat(1, 1, 1, W)  # [1, 1, H, W]
        coords = torch.cat([y, x], dim=1)  # [1, 2, H, W]

        freqs = 2 ** torch.arange(num_freqs) * torch.pi
        fourier_features = []
        for f in freqs:
            fourier_features.append(torch.sin(f * coords))
            fourier_features.append(torch.cos(f * coords))
        self.fourier_feature = torch.cat(
            fourier_features, dim=1
        )  # [1, (2*num_freqs*2), H, W]

        # self.proj = nn.Conv2d(2 * num_freqs * 2, C, 1)
        self.proj = SingleConv(
            2, 2 * num_freqs * 2, C, 1, 1, 0, norm_type=norm_type, act_type=act_type
        )

    def forward(self):
        return self.proj(self.fourier_feature)

    def to(self, *args, **kwargs):
        self = super().to(*args, **kwargs)
        self.fourier_feature = self.fourier_feature.to(*args, **kwargs)
        return self


class FourierEncoding3d(nn.Module):
    """
    3D Fourier / Sinusoidal Coordinate Encoding
    Input: feature map (B, C, D, H, W)
    Output: coordinate encoding (1, C, D, H, W)
    """

    def __init__(
        self,
        num_channels,
        depth,
        height,
        width,
        num_freqs=6,
        norm_type="InstanceNorm",
        act_type="ReLU",
    ):
        super().__init__()
        C, D, H, W = num_channels, depth, height, width
        x = (
            torch.linspace(0, 1, W).view(1, 1, 1, 1, W).repeat(1, 1, D, H, 1)
        )  # [1, 1, D, H, W]
        y = (
            torch.linspace(0, 1, H).view(1, 1, 1, H, 1).repeat(1, 1, D, 1, W)
        )  # [1, 1, D, H, W]
        z = (
            torch.linspace(0, 1, D).view(1, 1, D, 1, 1).repeat(1, 1, 1, H, W)
        )  # [1, 1, D, H, W]
        coords = torch.cat([z, y, x], dim=1)  # [1, 3, D, H, W]

        freqs = 2 ** torch.arange(num_freqs) * torch.pi
        fourier_features = []
        for f in freqs:
            fourier_features.append(torch.sin(f * coords))
            fourier_features.append(torch.cos(f * coords))
        self.fourier_feature = torch.cat(
            fourier_features, dim=1
        )  # [1, (2*num_freqs*3), D, H, W]

        # self.proj = nn.Conv3d((2 * num_freqs * 3), C, 1)
        self.proj = SingleConv(
            3, 2 * num_freqs * 3, C, 1, 1, 0, norm_type=norm_type, act_type=act_type
        )

    def forward(self):
        return self.proj(self.fourier_feature)

    def to(self, *args, **kwargs):
        self = super().to(*args, **kwargs)
        self.fourier_feature = self.fourier_feature.to(*args, **kwargs)
        return self
