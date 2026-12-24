import torch
import torch.nn as nn
from monai.losses import DiceLoss
from torch.nn import MSELoss

from losses.ncc import NCCLoss


class RegisterLoss(nn.Module):
    """Registration Loss."""

    def __init__(
        self,
        lambda_mse: float = 1.0,
        lambda_ncc: float = 1.0,
        lambda_dice: float = 1.0,
        num_classes: int = 1,
    ):
        super().__init__()
        assert (lambda_mse != 0.0) or (lambda_ncc != 0.0) or (lambda_dice != 0.0), (
            "At least one loss should be used."
        )
        self.lambda_mse = lambda_mse
        self.lambda_ncc = lambda_ncc
        self.lambda_dice = lambda_dice
        self.num_classes = num_classes
        self.mse_loss = MSELoss()
        self.ncc_loss = NCCLoss()
        self.dice_loss = DiceLoss(
            include_background=True, to_onehot_y=True, softmax=True
        )

    def forward(
        self,
        predicted_img: torch.Tensor,
        target_img: torch.Tensor,
        predicted_seg: torch.Tensor = None,
        target_seg: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.lambda_mse != 0.0:
            self.mse = self.mse_loss(predicted_img, target_img)
        else:
            self.mse = 0
        if self.lambda_ncc != 0.0:
            self.ncc = self.ncc_loss(predicted_img, target_img)
        else:
            self.ncc = 0
        if self.lambda_dice != 0.0:
            self.dice = self.dice_loss(predicted_seg, target_seg)
        else:
            self.dice = 0

        total_loss = (
            self.lambda_mse * self.mse
            + self.lambda_ncc * self.ncc
            + self.lambda_dice * self.dice
        )
        return total_loss


class RegisterLossUnsupervised(nn.Module):
    """Registration Loss for Unsupervised Learning."""

    def __init__(
        self,
        lambda_mse: float = 1.0,
        lambda_ncc: float = 1.0,
    ):
        super().__init__()
        assert (lambda_mse != 0.0) or (lambda_ncc != 0.0), (
            "At least one loss should be used."
        )
        self.lambda_mse = lambda_mse
        self.lambda_ncc = lambda_ncc
        self.mse_loss = MSELoss()
        self.ncc_loss = NCCLoss()

    def forward(
        self, predicted_img: torch.Tensor, target_img: torch.Tensor
    ) -> torch.Tensor:
        if self.lambda_mse != 0.0:
            self.mse = self.mse_loss(predicted_img, target_img)
        else:
            self.mse = 0
        if self.lambda_ncc != 0.0:
            self.ncc = self.ncc_loss(predicted_img, target_img)
        else:
            self.ncc = 0

        total_loss = self.lambda_mse * self.mse + self.lambda_ncc * self.ncc
        return total_loss
