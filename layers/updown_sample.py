import torch.nn as nn
import torch.nn.functional as nnf


class InterpolateUpsampling(nn.Module):
    """
    Args:
        mode (str): algorithm used for upsampling:
            'nearest' | 'linear' | 'bilinear' | 'trilinear' | 'area'.
            Default: 'nearest'
            used only if transposed_conv is False
    """

    def __init__(self, upscale_factor, mode="nearest"):
        super().__init__()
        self.mode = mode
        self.upscale_factor = upscale_factor

    def forward(self, x):
        # upsample the input and return
        if len(x.shape) == 4:
            _, _, H, W = x.shape
            return nnf.interpolate(
                x,
                size=(H * self.upscale_factor, W * self.upscale_factor),
                mode=self.mode,
            )
        if len(x.shape) == 5:
            _, _, D, H, W = x.shape
            return nnf.interpolate(
                x,
                size=(
                    D * self.upscale_factor,
                    H * self.upscale_factor,
                    W * self.upscale_factor,
                ),
                mode=self.mode,
            )
        else:
            raise ValueError(f"x shape ({x.shape}) is not supported.")


class PixelUnshuffle2d(nn.Module):
    def __init__(self, downscale_factor):
        super().__init__()
        self.downscale_factor = downscale_factor

    def forward(self, x):
        scale = self.downscale_factor
        batch_size, in_channels, in_height, in_width = x.size()

        out_channels = in_channels * (scale**2)
        out_height = in_height // scale
        out_width = in_width // scale

        x = x.view(
            batch_size,
            in_channels,
            out_height,
            scale,
            out_width,
            scale,
        )
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        return x.view(batch_size, out_channels, out_height, out_width)


class PixelShuffle3d(nn.Module):
    """
    This class is a 3d version of pixelshuffle.
    """

    def __init__(self, upscale_factor):
        """
        :param scale: upsample scale
        """
        super().__init__()
        self.upscale_factor = upscale_factor

    def forward(self, x):
        batch_size, in_channels, in_depth, in_height, in_width = x.size()
        out_channels = in_channels // self.upscale_factor**3

        out_depth = in_depth * self.upscale_factor
        out_height = in_height * self.upscale_factor
        out_width = in_width * self.upscale_factor

        x_view = x.contiguous().view(
            batch_size,
            out_channels,
            self.upscale_factor,
            self.upscale_factor,
            self.upscale_factor,
            in_depth,
            in_height,
            in_width,
        )

        y = x_view.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        return y.view(batch_size, out_channels, out_depth, out_height, out_width)


class PixelUnshuffle3d(nn.Module):
    def __init__(self, downscale_factor):
        super().__init__()
        self.downscale_factor = downscale_factor

    def forward(self, x):
        scale = self.downscale_factor
        batch_size, in_channels, in_depth, in_height, in_width = x.size()

        out_channels = in_channels * (scale**3)
        out_depth = in_depth // scale
        out_height = in_height // scale
        out_width = in_width // scale

        x = x.view(
            batch_size,
            in_channels,
            out_depth,
            scale,
            out_height,
            scale,
            out_width,
            scale,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        return x.view(batch_size, out_channels, out_depth, out_height, out_width)
