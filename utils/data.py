import math
import random
from typing import Any, List, Tuple, Union

import numpy as np
import torch


def parse_rotate_param(theta_range: Union[List, Tuple, float], dim: int) -> Tuple:
    if isinstance(theta_range, list) or isinstance(theta_range, tuple):
        if dim == 2:
            assert len(theta_range) == 1, "Dimension does not match!"
        else:
            assert len(theta_range) == 3, "Dimension does not match!"
    else:
        if dim == 2:
            thetas = [theta_range]
        else:
            thetas = [theta_range] * dim

    for i in range(len(thetas)):
        thetas[i] = math.radians(thetas[i])

    return tuple(thetas)


def parse_translate_param(
    translate_range: Union[List, Tuple, float], dim: int
) -> Tuple:
    if isinstance(translate_range, list) or isinstance(translate_range, tuple):
        assert len(translate_range) == dim, "Dimension does not match!"
    else:
        translates = [translate_range] * dim
    return tuple(translates)


def parse_scale_param(scale_range: Union[List, Tuple, float], dim: int) -> Tuple:
    if isinstance(scale_range, list) or isinstance(scale_range, tuple):
        assert len(scale_range) == dim, "Dimension does not match!"
    else:
        translates = [scale_range] * dim
    return tuple(translates)


def parse_shear_param(shear_range: Union[List, Tuple, float], dim: int) -> Tuple:
    if isinstance(shear_range, list) or isinstance(shear_range, tuple):
        if dim == 2:
            assert len(shear_range) == 2, "Dimension does not match!"
        else:
            assert len(shear_range) == 6, "Dimension does not match!"
    else:
        if dim == 2:
            shears = [shear_range] * 2
        else:
            shears = [shear_range] * 6

    for i in range(len(shears)):
        shears[i] = math.radians(shears[i])

    return tuple(shears)


def reset_data(fixed_data_list, moving_data_list, shuffle=False):
    fixed_len, moving_len = len(fixed_data_list), len(moving_data_list)
    fixed_indices, moving_indices = list(range(fixed_len)), list(range(moving_len))
    if shuffle:
        random.shuffle(fixed_indices)
        random.shuffle(moving_indices)
    data_list = []
    if fixed_len == moving_len:
        for fixed_i, moving_i in zip(fixed_indices, moving_indices, strict=True):
            fixed_dict, moving_dict = (
                fixed_data_list[fixed_i],
                moving_data_list[moving_i],
            )
            data_dict = {}
            for k, v in fixed_dict.items():
                if k == "set":
                    continue
                data_dict[f"fixed_{k}"] = v
            for k, v in moving_dict.items():
                if k == "set":
                    continue
                data_dict[f"moving_{k}"] = v
            data_list.append(data_dict)
    else:
        for fixed_i in fixed_indices:
            fixed_dict = fixed_data_list[fixed_i]
            for moving_i in moving_indices:
                data_dict = {}
                moving_dict = moving_data_list[moving_i]
                for k, v in fixed_dict.items():
                    if k == "set":
                        continue
                    data_dict[f"fixed_{k}"] = v
                for k, v in moving_dict.items():
                    if k == "set":
                        continue
                    data_dict[f"moving_{k}"] = v
                data_list.append(data_dict)
    return np.array(data_list)


def set_data(
    fixed_data_list: list[dict[str, Any]],
    moving_data_list: list[dict[str, Any]],
    shuffle: bool = False,
) -> list[dict[str, Any]]:
    fixed_len, moving_len = len(fixed_data_list), len(moving_data_list)
    assert fixed_len == moving_len, (
        "Fixed and moving data lists must have the same length."
    )

    fixed_indices, moving_indices = list(range(fixed_len)), list(range(moving_len))
    if shuffle:
        random.shuffle(moving_indices)

    data_list = []
    fixed_is = []
    for fixed_i in fixed_indices:
        fixed_dict = fixed_data_list[fixed_i]
        fixed_is.append(fixed_i)
        for moving_i in moving_indices:
            if (fixed_i == moving_i) or (moving_i in fixed_is):
                continue

            data_dict = {}
            moving_dict = moving_data_list[moving_i]
            for k, v in fixed_dict.items():
                if k == "set":
                    continue
                data_dict[f"fixed_{k}"] = v
            for k, v in moving_dict.items():
                if k == "set":
                    continue
                data_dict[f"moving_{k}"] = v
            data_list.append(data_dict)

    return data_list


def sample_valid_coordinates_2d_torch(
    image: torch.Tensor, num_points: int, point_space: str = "norm"
) -> torch.Tensor:
    _, H, W = image.shape
    eps = 0
    mask = image > eps
    indices = []
    for i in range(num_points):
        # print(f"{i+1}/{num_points}")
        hit = 0
        while hit == 0:
            sample = torch.zeros_like(image)
            sampled_h = np.random.randint(0, H)
            sampled_w = np.random.randint(0, W)
            sample[:, sampled_h, sampled_w] = 1
            hit = (sample * mask).sum()
            if hit == 1:
                if point_space == "norm":
                    indices.append([sampled_w / W, sampled_h / H])
                else:
                    indices.append([sampled_w, sampled_h])

    return torch.tensor(indices).view(1, num_points, 2)


def sample_valid_coordinates_3d_torch(
    image: torch.Tensor, num_points: int, point_space: str = "norm"
) -> torch.Tensor:
    _, H, W, D = image.shape
    eps = 1e-1
    mask = image > eps
    indices = []
    for i in range(num_points):
        # print(f"{i+1}/{num_points}")
        hit = 0
        while hit == 0:
            sample = torch.zeros_like(image)
            sampled_h = np.random.randint(0, H)
            sampled_w = np.random.randint(0, W)
            sampled_d = np.random.randint(0, D)
            sample[:, sampled_h, sampled_w, sampled_d] = 1
            hit = (sample * mask).sum()
            if hit == 1:
                if point_space == "norm":
                    indices.append([sampled_d / D, sampled_w / W, sampled_h / H])
                else:
                    indices.append([sampled_d, sampled_w, sampled_h])

    return torch.tensor(indices).view(1, num_points, 3)


def sample_valid_coordinates_torch(
    images: torch.Tensor,
    num_points: int,
    dim: int,
    point_space: str = "norm",
    indexing: str = "ij",
) -> torch.Tensor:
    """
    images: input images, (B, 1, dim1, dim2) or (B, 1, dim1, dim2, dim3)
    num_points: number of points
    dim: Dimension, either 2 or 3
    point_space: "norm" or else
    indexing: "xy" or "ij"

    Returns:
      points: Normalized coordinates in [0, 1], (B, num_points, dim)
    """
    if dim == 2:
        coords = sample_valid_coordinates_2d_torch(
            images, num_points, point_space=point_space
        )
    elif dim == 3:
        coords = sample_valid_coordinates_3d_torch(
            images, num_points, point_space=point_space
        )
    else:
        raise NotImplementedError
    if indexing == "ij":
        coords = coords.flip(-1)
    return coords


def sample_valid_coordinates_2d_np(
    image: np.ndarray, num_points: int, point_space: str = "norm"
) -> np.ndarray:
    _, H, W = image.shape
    eps = 1e-4
    mask = image > eps
    indices = []
    for i in range(num_points):
        # print(f"{i+1}/{num_points}")
        hit = 0
        while hit == 0:
            sample = np.zeros_like(image)
            sampled_h = np.random.randint(0, H)
            sampled_w = np.random.randint(0, W)
            sample[:, sampled_h, sampled_w] = 1
            hit = (sample * mask).sum()
            if hit == 1:
                if point_space == "norm":
                    indices.append([sampled_w / W, sampled_h / H])
                else:
                    indices.append([sampled_w, sampled_h])

    return np.array(indices)[None, ...]


def sample_valid_coordinates_3d_np(
    image: np.ndarray, num_points: int, point_space: str = "norm"
) -> np.ndarray:
    _, H, W, D = image.shape
    eps = 1e-1
    mask = image > eps
    indices = []
    for i in range(num_points):
        # print(f"{i+1}/{num_points}")
        hit = 0
        while hit == 0:
            sample = np.zeros_like(image)
            sampled_h = np.random.randint(0, H)
            sampled_w = np.random.randint(0, W)
            sampled_d = np.random.randint(0, D)
            sample[:, sampled_h, sampled_w, sampled_d] = 1
            hit = (sample * mask).sum()
            if hit == 1:
                if point_space == "norm":
                    indices.append([sampled_d / D, sampled_w / W, sampled_h / H])
                else:
                    indices.append([sampled_d, sampled_w, sampled_h])

    return np.array(indices).reshape(1, num_points, 3)


def sample_valid_coordinates_np(
    images: np.ndarray,
    num_points: int,
    dim: int,
    point_space: str = "norm",
    indexing: str = "ij",
) -> np.ndarray:
    """
    images: input images, (B, 1, dim1, dim2) or (B, 1, dim1, dim2, dim3)
    num_points: number of points
    dim: Dimension, either 2 or 3
    point_space: "norm" or else
    indexing: "xy" or "ij"

    Returns:
      points: Normalized coordinates in [0, 1], (B, num_points, dim)
    """
    if dim == 2:
        coords = sample_valid_coordinates_2d_np(
            images, num_points, point_space=point_space
        )
    elif dim == 3:
        coords = sample_valid_coordinates_3d_np(
            images, num_points, point_space=point_space
        )
    else:
        raise NotImplementedError
    if indexing == "ij":
        coords = coords[..., ::-1]
    return coords


def sample_points_torch(
    images: torch.Tensor,
    num_points: int,
    dim: int,
    point_space: str = "norm",
    indexing: str = "ij",
) -> torch.Tensor:
    B = images.shape[0]
    ref_points_list = []
    for b in range(B):
        ref_points_list.append(
            sample_valid_coordinates_torch(
                images[b],
                num_points,
                dim,
                point_space,
                indexing,
            )
        )
    ref_points = torch.concat(ref_points_list, dim=0)
    return ref_points


def sample_points_np(
    images: np.ndarray,
    num_points: int,
    dim: int,
    point_space: str = "norm",
    indexing: str = "ij",
) -> np.ndarray:
    B = images.shape[0]
    ref_points_list = []
    for b in range(B):
        ref_points_list.append(
            sample_valid_coordinates_np(
                images[b],
                num_points,
                dim,
                point_space,
                indexing,
            )
        )
    ref_points = np.concatenate(ref_points_list, axis=0)
    return ref_points
