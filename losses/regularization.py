import numpy as np
import torch
import torch.nn as nn


def compute_group_lasso_norm(tensor):
    """Computes the group lasso norm of a tensor of shape [B, C, (D,) H, W], where C is the number
    of groups (keypoints), and (D,) H, W the spatial dimensions.
    :param tensor: input tensor of shape [B, C(*N), *]
    """
    num_dims = len(tensor.shape) - 2
    dim_to_group = [d + 2 for d in range(num_dims)]
    group_norm2 = torch.norm(tensor, p=2, dim=dim_to_group) / np.prod(
        tensor.shape[-num_dims:]
    )
    group_lasso_norm = torch.norm(group_norm2, p=1) / np.prod(group_norm2.shape)
    return group_lasso_norm


class EnergyRegularLoss(nn.Module):
    def __init__(self, lambda_group_lasso):
        super().__init__()
        self.lambda_group_lasso = lambda_group_lasso

    def forward(self, feat_x, feat_y):
        group_lasso_norm_x = compute_group_lasso_norm(feat_x)
        group_lasso_norm_y = compute_group_lasso_norm(feat_y)
        group_lasso_loss = (group_lasso_norm_x + group_lasso_norm_y) / 2
        return self.lambda_group_lasso * group_lasso_loss
