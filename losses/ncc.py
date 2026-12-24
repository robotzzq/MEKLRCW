from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as nnf
from torch.nn import MSELoss


class NCCLoss(torch.nn.Module):
    """
    local (over window) normalized cross correlation
    """

    def __init__(self, win: int = 7, eps: float = 1e-6):
        super().__init__()
        # self.dim = dim
        self.win = win
        self.eps = eps
        self.w_temp = win

    def forward(self, I: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        if len(I.shape) == 4:
            dim = 2
        elif len(I.shape) == 5:
            dim = 3
        else:
            raise ValueError("Input tensor must be 4D or 5D.")

        win_size_1d = self.w_temp

        # set window size
        if self.win is None:
            self.win = [5] * dim
        else:
            self.win = [self.w_temp] * dim

        weight_win_size = self.w_temp
        if dim == 2:
            weight = torch.ones(
                (1, 1, weight_win_size, weight_win_size),
                device=I.device,
                requires_grad=False,
            )
        else:
            weight = torch.ones(
                (1, 1, weight_win_size, weight_win_size, weight_win_size),
                device=I.device,
                requires_grad=False,
            )

        # compute CC squares
        I2 = I * I
        J2 = J * J
        IJ = I * J

        # compute filters
        # compute local sums via convolution
        if dim == 2:
            conv_fn = nnf.conv2d
        else:
            conv_fn = nnf.conv3d

        I_sum = conv_fn(I, weight, padding=int(win_size_1d / 2))
        J_sum = conv_fn(J, weight, padding=int(win_size_1d / 2))
        I2_sum = conv_fn(I2, weight, padding=int(win_size_1d / 2))
        J2_sum = conv_fn(J2, weight, padding=int(win_size_1d / 2))
        IJ_sum = conv_fn(IJ, weight, padding=int(win_size_1d / 2))

        # compute cross correltorch.
        win_size = win_size_1d**dim
        u_I = I_sum / win_size
        u_J = J_sum / win_size

        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size

        cc = cross * cross / (I_var * J_var + self.eps)

        # return negative cc.
        return 1 - torch.mean(cc)


class DeepSupervisionNCCLoss(torch.nn.Module):
    """
    local (over window) normalized cross correlation
    """

    def __init__(
        self,
        # ndim: int = 3,
        win: Union[int, None] = None,
        eps: float = 1e-5,
        num_scale: int = 3,
        kernel: int = 3,
    ):
        super().__init__()
        # self.ndim = ndim
        self.num_scale = num_scale
        self.kernel = kernel
        self.similarity_metric = []

        for i in range(num_scale):
            self.similarity_metric.append(NCCLoss(win=win - (i * 2), eps=eps))

    def forward(self, I: torch.Tensor, J: torch.Tensor) -> torch.Tensor:
        if len(I.shape) == 4:
            avg_pool_fn = nnf.avg_pool2d
        elif len(I.shape) == 5:
            avg_pool_fn = nnf.avg_pool3d
        else:
            raise ValueError("Input tensor must be 4D or 5D.")

        total_NCC = []
        for i in range(self.num_scale):
            current_NCC = self.similarity_metric[i](I, J)
            total_NCC.append(current_NCC / (2**i))

            I = avg_pool_fn(
                I,
                kernel_size=self.kernel,
                stride=2,
                padding=self.kernel // 2,
                count_include_pad=False,
            )
            J = avg_pool_fn(
                J,
                kernel_size=self.kernel,
                stride=2,
                padding=self.kernel // 2,
                count_include_pad=False,
            )

        return sum(total_NCC)


class NCCMSELoss(nn.Module):
    """
    NCC with MSE loss.
    """

    def __init__(
        self,
        ncc_win: int = 7,
        ncc_weight: float = 0.5,
        mse_weight: float = 0.5,
    ):
        super().__init__()
        self.ncc_weight = ncc_weight
        self.mse_weight = mse_weight
        self.ncc = NCCLoss(win=ncc_win)
        self.mse = MSELoss()

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        ncc_loss = self.ncc(y_true, y_pred)
        mse_loss = self.mse(y_true, y_pred)
        return (
            self.ncc_weight * ncc_loss + self.mse_weight * mse_loss,
            mse_loss,
            ncc_loss,
        )
