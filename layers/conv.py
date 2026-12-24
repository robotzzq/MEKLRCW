from torch import nn


class SingleConv(nn.Sequential):
    """
    Basic convolutional module consisting of a Conv3d, non-linearity and optional
    batchnorm/instancenorm/groupnorm. The order
    of operations can be specified via the `order` parameter

    Args:
        num_dims (int): number of input dimensions
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        kernel_size (int or tuple): size of the convolving kernel
        padding (int or tuple): add zero-padding
    """

    def __init__(
        self,
        num_dims,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        norm_type="InstanceNorm",
        act_type="ReLU",
        **kwargs,
    ):
        super().__init__()
        Conv = getattr(nn, f"Conv{num_dims:d}d")
        if norm_type != "GroupNorm":
            Norm = getattr(nn, f"{norm_type}{num_dims:d}d")
        else:
            Norm = nn.GroupNorm
        Act = getattr(nn, f"{act_type}")

        self.add_module(
            "conv",
            Conv(in_channels, out_channels, kernel_size, stride, padding, bias=False),
        )
        if norm_type == "GroupNorm":
            if out_channels < kwargs["num_groups"]:
                num_groups = 1
            else:
                num_groups = kwargs["num_groups"]
            self.add_module(
                "norm", Norm(num_groups=num_groups, num_channels=out_channels)
            )
        elif norm_type == "InstanceNorm":
            self.add_module("norm", Norm(out_channels, affine=True))
        else:
            self.add_module("norm", Norm(out_channels))
        self.add_module("act", Act())


class DoubleConv(nn.Sequential):
    """
    A module consisting of two consecutive convolution layers (e.g. BatchNorm3d+ReLU+Conv3d).
    We use (Conv3d+ReLU+GroupNorm3d) by default.
    This can be changed however by providing the 'order' argument, e.g. in order
    to change to Conv3d+BatchNorm3d+ELU use order='cbe'.
    Use padded convolutions to make sure that the output (H_out, W_out) is the same
    as (H_in, W_in), so that you don't have to crop in the decoder path.

    Args:
        num_dims (int): number of input dimensions
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        kernel_size (int or tuple): size of the convolving kernel
        padding (int or tuple): add zero-padding added to all three sides of the input
    """

    def __init__(
        self,
        num_dims,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        norm_type="InstanceNorm",
        act_type="ReLU",
        **kwargs,
    ):
        mid_channels = (in_channels + out_channels) // 2
        super().__init__()
        # conv1
        self.add_module(
            "conv1",
            SingleConv(
                num_dims,
                in_channels,
                mid_channels,
                kernel_size,
                stride,
                padding,
                norm_type,
                act_type,
                **kwargs,
            ),
        )
        # conv2
        self.add_module(
            "conv2",
            SingleConv(
                num_dims,
                mid_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                norm_type,
                act_type,
                **kwargs,
            ),
        )


class ResBlock(nn.Module):
    """
    A module consisting of two consecutive convolution layers (e.g. BatchNorm3d+ReLU+Conv3d).
    We use (Conv3d+ReLU+GroupNorm3d) by default.
    This can be changed however by providing the 'order' argument, e.g. in order
    to change to Conv3d+BatchNorm3d+ELU use order='cbe'.
    Use padded convolutions to make sure that the output (H_out, W_out) is the same
    as (H_in, W_in), so that you don't have to crop in the decoder path.

    Args:
        num_dims (int): number of input dimensions
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        encoder (bool): if True we're in the encoder path, otherwise we're in the decoder
        kernel_size (int or tuple): size of the convolving kernel
        padding (int or tuple): add zero-padding added to all three sides of the input
    """

    def __init__(
        self,
        num_dims,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        norm_type="InstanceNorm",
        act_type="ReLU",
        **kwargs,
    ):
        super().__init__()
        mid_channels = (in_channels + out_channels) // 2

        Conv = getattr(nn, f"Conv{num_dims:d}d")
        if norm_type != "GroupNorm":
            Norm = getattr(nn, f"{norm_type}{num_dims:d}d")
        else:
            Norm = nn.GroupNorm
        Act = getattr(nn, f"{act_type}")

        conv1 = Conv(
            in_channels, mid_channels, kernel_size, stride, padding, bias=False
        )
        conv2 = Conv(
            mid_channels, out_channels, kernel_size, stride, padding, bias=False
        )
        conv_shortcut = Conv(in_channels, out_channels, 1, bias=False)
        if norm_type == "GroupNorm":
            if mid_channels < kwargs["num_groups"]:
                num_groups = 1
            else:
                num_groups = kwargs["num_groups"]
            norm1 = Norm(num_groups=num_groups, num_channels=mid_channels)
            if out_channels < kwargs["num_groups"]:
                num_groups = 1
            else:
                num_groups = kwargs["num_groups"]
            norm2 = Norm(num_groups=num_groups, num_channels=out_channels)
        elif norm_type == "InstanceNorm":
            norm1 = Norm(mid_channels, affine=True)
            norm2 = Norm(out_channels, affine=True)
            norm_shortcut = Norm(out_channels, affine=True)
        else:
            norm1 = Norm(mid_channels)
            norm2 = Norm(out_channels)
            norm_shortcut = Norm(out_channels)

        act1 = Act()

        self.conv1 = nn.Sequential(conv1, norm1, act1)
        self.conv2 = nn.Sequential(conv2, norm2)
        self.short_cut = nn.Sequential(conv_shortcut, norm_shortcut)
        self.act2 = Act()

    def forward(self, x):
        x_short_cut = self.short_cut(x)
        x = self.conv1(x)
        x = self.conv2(x)
        out = self.act2(x + x_short_cut)
        return out
