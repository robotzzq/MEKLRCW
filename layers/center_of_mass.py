import torch
import torch.nn.functional as nnf
from torch import nn


def compute_center_of_mass(
    x: torch.Tensor,
    channel_wise: bool = False,
    align_corners: bool = False,
    indexing: str = "ij",
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    x: [B, C, H, W] or [B, C, D, H, W]
    """
    assert indexing in ["xy", "ij"]
    dim = len(x.shape) - 2
    B, C = x.shape[:2]
    if not channel_wise:
        x = torch.sum(x, dim=1, keepdim=True)
    x_sum = torch.sum(x, dim=tuple(range(2, len(x.shape))))
    id_mat = torch.eye(dim + 1).repeat(B, 1, 1).to(x.device)
    id_grid = nnf.affine_grid(id_mat[:, :dim, :], x.shape, align_corners=align_corners)
    id_grid = id_grid[:, None, ...]
    if dim == 2:  # x: [B, C, H, W]
        # id_grid = id_grid.repeat(1, C, 1, 1, 1)  # grid: [B, C, H, W, 2]
        sum_x = torch.sum(x * id_grid[..., 0], dim=(2, 3))  # [B, C]
        sum_y = torch.sum(x * id_grid[..., 1], dim=(2, 3))  # [B, C]
        cm_x, cm_y = sum_x / (x_sum + eps), sum_y / (x_sum + eps)
        if indexing == "xy":
            return torch.stack([cm_x, cm_y], dim=-1)  # [B, C, 2]
        else:
            return torch.stack([cm_y, cm_x], dim=-1)  # [B, C, 2]
    else:  # x: [B, C, D, H, W]
        # id_grid = id_grid.repeat(1, C, 1, 1, 1, 1)  # grid: [B, C, D, H, W, 3]
        sum_x = torch.sum(x * id_grid[..., 0], dim=(2, 3, 4))
        sum_y = torch.sum(x * id_grid[..., 1], dim=(2, 3, 4))
        sum_z = torch.sum(x * id_grid[..., 2], dim=(2, 3, 4))
        cm_x = sum_x / (x_sum + eps)
        cm_y = sum_y / (x_sum + eps)
        cm_z = sum_z / (x_sum + eps)

        if indexing == "xy":
            return torch.stack([cm_z, cm_y, cm_x], dim=-1)  # [B, C, 3]
        else:
            return torch.stack([cm_x, cm_y, cm_z], dim=-1)  # [B, C, 3]


class CenterOfMassAligner(nn.Module):
    def __init__(
        self,
        mode: str = "bilinear",
        padding_mode: str = "zeros",
        align_corners: bool = False,
        # indexing: str = "xy",
    ):
        super().__init__()
        # assert indexing in ["xy", "ij"]
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners
        # self.indexing = indexing

    def forward(
        self, target: torch.Tensor, source: torch.Tensor
    ) -> tuple[torch.Tensor]:
        assert (target.shape == source.shape) and (target.shape[1] == 1)
        device = target.device
        dim = len(target.shape) - 2
        B = target.shape[0]

        # [B, 1, 2] or [B, 1, 3]
        target_centers = compute_center_of_mass(
            target, align_corners=self.align_corners, indexing="ij"
        )
        source_centers = compute_center_of_mass(
            source, align_corners=self.align_corners, indexing="ij"
        )
        inv_center_mat = torch.eye(dim + 1).repeat(B, 1, 1).to(device)
        inv_center_mat[:, 0:-1, -1] = source_centers[:, 0, :] - target_centers[:, 0, :]
        center_mat = torch.inverse(inv_center_mat)
        grid = nnf.affine_grid(
            inv_center_mat[:, :-1, :],
            source.shape,
            align_corners=self.align_corners,
        )
        centered = nnf.grid_sample(
            source,
            grid,
            mode="bilinear",
            padding_mode=self.padding_mode,
            align_corners=self.align_corners,
        )
        return centered, center_mat


class CenterOfMass(nn.Module):
    def __init__(
        self,
        align_corners: bool = False,
        indexing: str = "xy",
    ):
        super().__init__()
        assert indexing in ["xy", "ij"]
        self.align_corners = align_corners
        self.indexing = indexing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_centers = compute_center_of_mass(
            x, align_corners=self.align_corners, indexing=self.indexing
        )
        return x_centers
