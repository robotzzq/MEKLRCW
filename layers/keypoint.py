import torch
import torch.nn as nn
import torch.nn.functional as nnf
import torch.utils.checkpoint as cp


def convert_points_voxel2norm(points, grid_sizes):
    """
    Reverse rescale points from a uniform voxel grid to the normalized space [-1, 1].

    Args:
        points (bs, num_points, dim): Array of points in the voxel space.
        grid_sizes (bs, dim): Array of grid sizes for each dimension.

    Returns:
        Array of points in the normalized space [-1, 1].
    """
    grid_sizes = torch.tensor(grid_sizes).to(points.device)
    assert grid_sizes.shape[-1] == points.shape[-1], "Dimensions don't match"
    rescaled_points_shifted = points + 0.5
    normalized_points = (2 * rescaled_points_shifted / grid_sizes) - 1
    return normalized_points


def convert_points_norm2voxel(points, grid_sizes):
    """
    Rescale points from [-1, 1] to a uniform voxel grid with different sizes
    along each dimension.

    Args:
        points (bs, num_points, dim): Array of points in the normalized space
            [-1, 1].
        grid_sizes (bs, dim): Array of grid sizes for each dimension.

    Returns:
        Array of points in voxel space.
    """
    grid_sizes = torch.tensor(grid_sizes).to(points.device)
    assert grid_sizes.shape[-1] == points.shape[-1], "Dimensions don't match"
    translated_points = points + 1  # [-1, 1] -> [0, 2]
    scaled_points = (translated_points * grid_sizes) / 2  # [0, 2] -> [0, sz]
    rescaled_points = scaled_points - 0.5  # [0, sz] -> [-0.5, sz - 0.5] ？？？
    return rescaled_points


def convert_points_real2voxel(points, affine):
    """
    Convert points from uniform voxel grid to real world coordinates.

    Args:
        points (bs, num_points, dim): points in the normalized space [-1, 1].
        affine (bs, dim+1, dim+1): Square affine matrix
    """

    batch_size, num_points, _ = points.shape

    # Step 1: Convert to homogeneous coordinates by adding a column of ones
    ones = torch.ones(batch_size, num_points, 1).to(points.device)
    points = torch.cat([points, ones], dim=2)

    # Step 2: Compute the inverse affine matrices
    inverse_affine = torch.inverse(affine)

    # Step 3: Apply the inverse affine matrix
    points = torch.bmm(inverse_affine, points.permute(0, 2, 1)).permute(0, 2, 1)

    # Remove the homogeneous coordinate
    return points[:, :, :-1]


def convert_points_voxel2real(points, affine):
    """
    Convert points from uniform voxel grid to real world coordinates.

    Args:
        points (bs, num_points, dim): points in the normalized space [-1, 1].
        affine (bs, dim+1, dim+1): Square affine matrix
    """
    batch_size, num_points, _ = points.shape
    # Convert to homogeneous coordinates
    ones = torch.ones(batch_size, num_points, 1).to(points.device)
    points = torch.cat([points, ones], dim=2)

    # Apply the affine matrix
    # [B, N, dim+1] = [B, dim+1, dim+1] x [B, dim+1, N]
    real_world_points = torch.bmm(affine, points.permute(0, 2, 1)).permute(0, 2, 1)

    # Remove the homogeneous coordinate
    return real_world_points[:, :, :-1]


def convert_points_real2norm(real_world_points, affine_mats, voxel_sizes):
    """
    Converts points from real world coordinates to voxel coordinates
    (in the range [-1, 1]) using batch-specific affine matrices.

    Args:
        real_world_points (torch.Tensor): The tensor of real world points with
            shape (batch_size, num_points, dimension).
        affine_mats (torch.Tensor): The batch of affine matrices with shape
            (batch_size, dimension+1, dimension+1).
        voxel_sizes (torch.Tensor): The batch of voxel sizes with shape
            (batch_size, dimension).

    Returns:
        torch.Tensor: The points in voxel coordinates with shape
            (batch_size, num_points, dimension).
    """
    voxel_points = convert_points_real2voxel(real_world_points, affine_mats)
    return convert_points_voxel2norm(voxel_points, voxel_sizes)


def convert_points_norm2real(points, affine_mats, voxel_sizes):
    """
    Converts points from voxel coordinates (in the range [-1, 1]) to real world
    coordinates using batch-specific affine matrices.

    Args:
        points (torch.Tensor): The tensor of points with shape
            (batch_size, num_points, dimension).
        affine_mats (torch.Tensor): The batch of affine matrices with shape
            (batch_size, dimension+1, dimension+1).
        voxel_sizes (torch.Tensor): The batch of voxel sizes with shape
            (batch_size, dimension).

    Returns:
        torch.Tensor: The points in real world coordinates with shape
            (batch_size, num_points, dimension).
    """
    denormalized_points = convert_points_norm2voxel(points, voxel_sizes)
    # [-0.5, sz - 0.5]
    return convert_points_voxel2real(denormalized_points, affine_mats)


class CenterOfMass2d(nn.Module):
    def __init__(self, indexing="xy"):
        """2d center-of0mass layer.

        Args:
            indexing (str, optional): Can be 'ij' or 'xy'.
                If 'ij', uses matrix/image/voxel ordering.
                If 'xy', uses Cartesian ordering.
                See also: https://numpy.org/doc/stable/reference/generated/numpy.meshgrid.html.
        """
        super().__init__()
        assert indexing in ["xy", "ij"]
        self.indexing = indexing

    def forward(self, img):
        """
        x: tensor of shape [n_batch, chs, dimy, dimx]
        returns: center of mass in normalized coordinates [-1,1]x[-1,1],
            shape [n_batch, chs, 2]
        """
        img = nnf.relu(img)
        n_batch, chs, dimy, dimx = img.shape
        eps = 1e-8
        arangex = (
            torch.linspace(0, 1, dimx).float().view(1, 1, -1).repeat(n_batch, chs, 1)
        )
        arangey = (
            torch.linspace(0, 1, dimy).float().view(1, 1, -1).repeat(n_batch, chs, 1)
        )

        arangex, arangey = arangex.to(img.device), arangey.to(img.device)

        mx = img.sum(dim=-2)  # mass along the dimN, shape [n_batch, chs, dimN]
        Mx = mx.sum(dim=-1, keepdim=True) + eps  # total mass along dimN

        my = img.sum(dim=-1)
        My = my.sum(dim=-1, keepdim=True) + eps

        # center of mass along dimN, shape [n_batch, chs, 1]
        cx = (arangex * mx).sum(dim=-1, keepdim=True) / Mx
        cy = (arangey * my).sum(dim=-1, keepdim=True) / My

        # center of mass, shape [n_batch, chs, 2]
        if self.indexing == "xy":
            return torch.cat([cx, cy], dim=-1) * 2 - 1
        else:
            return torch.cat([cy, cx], dim=-1) * 2 - 1


class CenterOfMass3d(nn.Module):
    def __init__(self, indexing="xy"):
        """3d center-of-mass layer.

        Args:
            indexing (str, optional): Can be 'ij' or 'xy'.
                If 'ij', uses matrix/image/voxel ordering.
                If 'xy', uses Cartesian ordering.
                See also: https://numpy.org/doc/stable/reference/generated/numpy.meshgrid.html.
        """
        super().__init__()
        assert indexing in ["xy", "ij"]
        self.indexing = indexing

    def forward(self, vol):
        """
        vol: tensor of shape [n_batch, chs, dimz, dimy, dimx]
        returns: center of mass in normalized coordinates [-1,1]x[-1,1]x[-1,1],
        shape [n_batch, chs, 3]
        """
        vol = nnf.relu(vol)
        n_batch, chs, dimz, dimy, dimx = vol.shape
        eps = 1e-8
        arangex = (
            torch.linspace(0, 1, dimx).float().view(1, 1, -1).repeat(n_batch, chs, 1)
        )
        arangey = (
            torch.linspace(0, 1, dimy).float().view(1, 1, -1).repeat(n_batch, chs, 1)
        )
        arangez = (
            torch.linspace(0, 1, dimz).float().view(1, 1, -1).repeat(n_batch, chs, 1)
        )

        arangex, arangey, arangez = (
            arangex.to(vol.device),
            arangey.to(vol.device),
            arangez.to(vol.device),
        )

        mx = vol.sum(dim=(2, 3))  # mass along the dimN, shape [n_batch, chs, dimN]
        Mx = mx.sum(dim=-1, keepdim=True) + eps  # total mass along dimN

        my = vol.sum(dim=(2, 4))
        My = my.sum(dim=-1, keepdim=True) + eps

        mz = vol.sum(dim=(3, 4))
        Mz = mz.sum(dim=-1, keepdim=True) + eps

        # center of mass along dimN, shape [n_batch, chs, 1]
        cx = (arangex * mx).sum(dim=-1, keepdim=True) / Mx
        cy = (arangey * my).sum(dim=-1, keepdim=True) / My
        cz = (arangez * mz).sum(dim=-1, keepdim=True) / Mz

        # center of mass, shape [n_batch, chs, 3]
        if self.indexing == "xy":
            return torch.cat([cx, cy, cz], dim=-1) * 2 - 1
        else:
            return torch.cat([cz, cy, cx], dim=-1) * 2 - 1


def uniform_norm_grid(grid_shape, dim=3):
    if dim == 2:
        x = torch.linspace(-1, 1, grid_shape[2])
        y = torch.linspace(-1, 1, grid_shape[3])
        grid = torch.meshgrid(x, y, indexing="ij")
    else:
        x = torch.linspace(-1, 1, grid_shape[2])
        y = torch.linspace(-1, 1, grid_shape[3])
        z = torch.linspace(-1, 1, grid_shape[4])
        grid = torch.meshgrid(x, y, z, indexing="ij")
    grid = torch.stack(grid, dim=-1).float()
    return grid


class AffineEstimation(nn.Module):
    def __init__(self, num_dims=3):
        """
        Args:
            points_m: Moving points (batch, num_points, dim)
            points_f: Fixed points (batch, num_points, dim)
            w: Weights for the points (batch, num_points)
            dim: Dimensionality of the points (2 or 3)
            align_in_real_world_coords: if True, the points are aligned in
                real-world coordinates via its corresponding affine matrix.
                If set, the affine matrices and image shapes must be passed in.
            aff_m: Affine matrix for moving image
            aff_f: Affine matrix for fixed image
            shape_f: (L, W, D) Shape of the fixed image
            shape_m: (L, W, D) Shape of the moving image
        """
        self.num_dims = num_dims
        # Note we flip the order of the points here
        # inverse_transform_matrix = self._square(
        #     self.fit(self.points_f, self.points_m, w=w)
        # ).to(points_m)
        super().__init__()

    def fit(self, x, y, w=None):
        r"""
        Find A which is the solution to
        argmin_A \sum_i ||y_i - Ax_i||_2 = argmin_A ||Ax - y||_F
        Computes the closed-form affine equation: A = y x^T (x x^T)^(-1).

        If w provided, solves the weighted affine equation:
          A = y diag(w) x^T  (x diag(w) x^T)^(-1).
          See https://www.wikiwand.com/en/Weighted_least_squares.

        Args:
          x, y: [n_batch, n_points, dim]
          w: [n_batch, n_points]
        Returns:
          A: [n_batch, dim, dim+1]
        """
        # Take transpose as columns should be the points
        x = x.permute(0, 2, 1).float()
        y = y.permute(0, 2, 1).float()

        if w is not None:
            w = torch.diag_embed(w).float()

        # Convert y to homogenous coordinates
        ones = torch.ones(x.shape[0], 1, x.shape[2]).to(x)
        x = torch.cat([x, ones], 1)

        if w is not None:
            out = torch.bmm(x, w)
            out = torch.bmm(out, torch.transpose(x, -2, -1))
        else:
            out = torch.bmm(x, torch.transpose(x, -2, -1))  # xx^T

        inv = torch.linalg.pinv(out)
        if w is not None:
            out = torch.bmm(w, torch.transpose(x, -2, -1))
            out = torch.bmm(out, inv)
        else:
            out = torch.bmm(torch.transpose(x, -2, -1), inv)  # x^T (xx^T)^(-1)
        out = torch.bmm(y, out)  # y x^T (xx^T)^(-1)
        return out

    def _square(self, matrix):
        B = matrix.shape[0]
        square = torch.eye(self.num_dims + 1)
        square = square.repeat(B, 1, 1).to(matrix)
        square[:, : self.num_dims, : self.num_dims + 1] = matrix
        return square

    def forward(self, source, target, weights=None):
        # affine_mat = self.fit(points_f, points_m, w=weights)
        affine_mat = self.fit(source, target, w=weights)
        affine_mat = self._square(affine_mat).to(target)
        # D = affine_mat.shape[1]
        # affine_eps = 1e-4 * torch.eye(D).to(affine_mat)
        # return affine_mat + affine_eps
        return affine_mat


class AffineTransform(nn.Module):
    """Affine transformations.

    All keypoints must be passed in with matrix/image/voxel ordering
    (aka 'ij' indexing).
    When indexing into a 3D volume, volume[points[0], points[1], points[2]]
    In a flattened grid, the first dimension varies the fastest.
    """

    def __init__(
        self,
        matrix=None,
        inverse_matrix=None,
        dim=3,
    ):
        """
        Args:
            One of matrix or inverse_matrix must be provided
            dim: Dimensionality of the points (2 or 3)
        """
        super().__init__()
        self.dim = dim
        if matrix is not None and inverse_matrix is None:
            self.transform_matrix = matrix
            self.inverse_transform_matrix = torch.inverse(matrix)
        elif matrix is None and inverse_matrix is not None:
            self.inverse_transform_matrix = inverse_matrix
            self.transform_matrix = torch.inverse(inverse_matrix)
        else:
            raise ValueError("Only one of matrix or inverse_matrix should be provided")

    def _square(self, matrix):
        square = torch.eye(self.dim + 1)[None]
        square[:, : self.dim, : self.dim + 1] = matrix
        return square

    def affine_grid(self, grid_shape):
        """Create a grid of affine transformed coordinates with specified shape
        to be used in F.grid_sample().

        Args:
            grid_shape (B, 1, H, W) or (B, 1, H, W, D): Shape of the grid to create
            m_shape: (B, 1, H, W) or (B, 1, H, W, D): Resolution of moving image
                being interpolating

        Returns:
            transformed_grid (B, 1, H, W, D, dim): Affine grid in [-1, 1] space
        """
        grid = uniform_norm_grid(grid_shape, dim=self.dim)

        # Flatten the grid to (N x dim) array of voxel coordinates
        grid_flat = (
            grid.reshape(-1, self.dim).unsqueeze(0).to(self.transform_matrix)
        )  # Add batch dimension (1 x N x dim)

        moving_voxel_coords = self.get_inverse_transformed_points(grid_flat)
        transformed_grid = moving_voxel_coords.reshape(1, *grid_shape[2:], self.dim)

        return transformed_grid

    def get_flow_field(
        self,
        grid_shape,
        **kwargs,
    ):
        """
        If align_in_real_world_coords is False, we create the grid directly in
        [-1, 1] space.
        If align_in_real_world_coords is True, we assume the points are in voxel
        coordinates.
            Mathematically: y = A_f^-1 A A_m x = B x
            But, F.grid_sample requires the inverse: B^-1 = A_m^-1 A^-1 A_f
            Note that self.matrix already represents the inverse of A, because
            we register the fixed keypoints to moving keypoints in fit().

        Args:
            grid_shape (bs, 1, H, W, D): Shape of the grid to create
        """
        grid = self.affine_grid(grid_shape)
        # Flip because grid_sample expects 'xy' ordering.
        # See make_base_grid_5d()
        # in https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/AffineGridGenerator.cpp
        return grid.flip(-1)

    def get_forward_transformed_points(self, points):
        """Transforms a set of points in moving space to fixed space using the
        fitted matrix.
        If align_in_real_world_coords is False, computes:
            p_f = A p_m.
        If align_in_real_world_coords is True, points must be in voxel coordinates,
        computes:
            p_f = A_f^-1 A A_m p_m.
        """
        batch_size, num_points, _ = points.shape
        transform_matrix = self.transform_matrix[:, :-1, :]

        # Convert to homogeneous coordinates
        ones = torch.ones(batch_size, num_points, 1).to(points.device)
        points = torch.cat([points, ones], dim=2)
        points = torch.bmm(transform_matrix, points.permute(0, 2, 1)).permute(0, 2, 1)

        return points

    def get_inverse_transformed_points(self, points):
        """Transforms a set of points in fixed space to moving space using the
        fitted matrix.
        If align_in_real_world_coords is False, computes: p_m = A p_f.
        If align_in_real_world_coords is True, points must be in voxel coordinates,
            computes: p_m = A_m^-1 A^-1 A_f p_f.
        """
        batch_size, num_points, _ = points.shape
        transform_matrix = self.inverse_transform_matrix[:, :-1, :]

        # Transform real-world coordinates to the moving image space using the
        # registration affine.
        # Convert to homogeneous coordinates.
        ones = torch.ones(batch_size, num_points, 1).to(points.device)
        points = torch.cat([points, ones], dim=2)
        points = torch.bmm(transform_matrix, points.permute(0, 2, 1)).permute(0, 2, 1)

        return points


class AffineKeyPointAligner(AffineTransform):
    """Keypoint aligner for transformations that can be represented as a matrix.

    All keypoints must be passed in with matrix/image/voxel ordering (aka 'ij' indexing).
    When indexing into a 3D volume, volume[points[0], points[1], points[2]]
    In a flattened grid, the first dimension varies the fastest.
    """

    def __init__(
        self,
        points_m,
        points_f,
        w=None,
        dim=3,
        # align_in_real_world_coords=False,
        aff_m=None,
        aff_f=None,
        shape_m=None,
        shape_f=None,
    ):
        """
        Args:
            points_m: Moving points (batch, num_points, dim)
            points_f: Fixed points (batch, num_points, dim)
            w: Weights for the points (batch, num_points)
            dim: Dimensionality of the points (2 or 3)
            align_in_real_world_coords: if True, the points are aligned in
                real-world coordinates via its corresponding affine matrix.
                If set, the affine matrices and image shapes must be passed in.
            aff_m: Affine matrix for moving image
            aff_f: Affine matrix for fixed image
            shape_f: (L, W, D) Shape of the fixed image
            shape_m: (L, W, D) Shape of the moving image
        """
        self.dim = dim
        # self.align_in_real_world_coords = align_in_real_world_coords
        self.points_f = points_f
        self.points_m = points_m
        self.shape_f = shape_f
        self.shape_m = shape_m

        # Note we flip the order of the points here
        inverse_transform_matrix = self._square(
            self.fit(self.points_f, self.points_m, w=w)
        ).to(points_m)
        super().__init__(inverse_matrix=inverse_transform_matrix, dim=dim)

    def fit(self, x, y, w=None):
        r"""
        Find A which is the solution to
        argmin_A \sum_i ||y_i - Ax_i||_2 = argmin_A ||Ax - y||_F
        Computes the closed-form affine equation: A = y x^T (x x^T)^(-1).

        If w provided, solves the weighted affine equation:
          A = y diag(w) x^T  (x diag(w) x^T)^(-1).
          See https://www.wikiwand.com/en/Weighted_least_squares.

        Args:
          x, y: [n_batch, n_points, dim]
          w: [n_batch, n_points]
        Returns:
          A: [n_batch, dim, dim+1]
        """
        # Take transpose as columns should be the points
        x = x.permute(0, 2, 1).float()
        y = y.permute(0, 2, 1).float()

        if w is not None:
            w = torch.diag_embed(w).float()

        # Convert y to homogenous coordinates
        one = torch.ones(x.shape[0], 1, x.shape[2]).to(x)
        x = torch.cat([x, one], 1)

        if w is not None:
            out = torch.bmm(x, w)
            out = torch.bmm(out, torch.transpose(x, -2, -1))
        else:
            out = torch.bmm(x, torch.transpose(x, -2, -1))
        inv = torch.inverse(out)
        if w is not None:
            out = torch.bmm(w, torch.transpose(x, -2, -1))
            out = torch.bmm(out, inv)
        else:
            out = torch.bmm(torch.transpose(x, -2, -1), inv)
        out = torch.bmm(y, out)
        return out

    def get_forward_transformed_points(self, points):
        """Transforms a set of points in moving space to fixed space using
        the fitted matrix.
        If align_in_real_world_coords is False, computes:
            p_f = A p_m.
        If align_in_real_world_coords is True, points must be in voxel coordinates,
        computes:
            p_f = A_f^-1 A A_m p_m.
        """
        # if self.align_in_real_world_coords:
        #     points = convert_points_norm2real(points, self.aff_m, self.shape_m)

        points = super().get_forward_transformed_points(points)

        # if self.align_in_real_world_coords:
        #     points = convert_points_real2norm(points, self.aff_f, self.shape_f)
        return points

    def get_inverse_transformed_points(self, points):
        """Transforms a set of points in fixed space to moving space using
        the fitted matrix.
        If align_in_real_world_coords is False, computes:
            p_m = A p_f.
        If align_in_real_world_coords is True, points must be in voxel coordinates,
        computes:
            p_m = A_m^-1 A^-1 A_f p_f.
        """
        # Convert voxel coordinates to real-world coordinates in the fixed image space
        # if self.align_in_real_world_coords:
        #     points = convert_points_norm2real(points, self.aff_f, self.shape_f)

        points = super().get_inverse_transformed_points(points)

        # if self.align_in_real_world_coords:
        #     points = convert_points_real2norm(points, self.aff_m, self.shape_m)
        return points


class RigidKeyPointAligner(AffineKeyPointAligner):
    def fit(self, p1, p2, w=None):
        r"""
        Find R and T which is the solution to
        argmin_{R, T} \sum_i ||p2_i - (R * p1_i + T)||_2
        See https://ieeexplore.ieee.org/document/4767965


        Args:
          x, y: [n_batch, n_points, dim]
          w: [n_batch, n_points]
        Returns:
          A: [n_batch, dim, dim+1]
        """
        # Take transpose as columns should be the points
        p1 = p1.permute(0, 2, 1).float()
        p2 = p2.permute(0, 2, 1).float()

        # Calculate centroids
        if w is not None:
            w = w.float()
            # find weighed mean column wise
            p1_c = torch.sum(p1 * w, axis=2, keepdims=True)
            p2_c = torch.sum(p2 * w, axis=2, keepdims=True)
        else:
            p1_c = torch.mean(p1, axis=2, keepdim=True)
            p2_c = torch.mean(p2, axis=2, keepdim=True)

        # Subtract centroids
        q1 = p1 - p1_c
        q2 = p2 - p2_c

        if w is not None:
            q1 = q1 * w
            q2 = q2 * w

        # Calculate covariance matrix
        H = torch.bmm(q1, q2.transpose(1, 2))

        # Calculate singular value decomposition (SVD)
        U, _, Vt = torch.linalg.svd(H)  # the SVD of linalg gives you Vt
        Ut = U.transpose(1, 2)
        V = Vt.transpose(1, 2)
        R = torch.bmm(V, Ut)

        # assert torch.allclose(
        #     torch.linalg.det(R), torch.tensor(1.0)
        # ),
        # f"Rotation matrix of N-point registration not 1, see paper Arun et al.,
        # det={torch.linalg.det(R)}"

        # special reflection case
        dets = torch.det(R)
        dets = torch.unsqueeze(dets, -1)
        dets = torch.stack([torch.ones_like(dets), torch.ones_like(dets), dets], axis=1)
        dets = torch.cat([dets, dets, dets], axis=2)
        V = V * torch.sign(dets)

        # Calculate rotation matrix
        R = torch.bmm(V, Ut)

        # Calculate translation matrix
        T = p2_c - torch.bmm(R, p1_c)

        # Create augmented matrix
        aug_mat = torch.cat([R, T], axis=-1)
        return aug_mat


class TPS(nn.Module):
    """See https://github.com/cheind/py-thin-plate-spline/blob/master/thinplate/numpy.py"""

    def __init__(
        self,
        points_m,
        points_f,
        lmbda,
        w=None,
        dim=3,
        num_subgrids=4,
        use_checkpoint=False,
        # align_in_real_world_coords=False,
        aff_m=None,
        aff_f=None,
        shape_m=None,
        shape_f=None,
    ):
        """
        Arguments:
            align_in_real_world_coords: if True, the points are aligned in
                real-world coordinates via its corresponding affine matrix.
                If set, the affine matrices and image shapes must be passed in.
            aff_m: Affine matrix for moving image
            aff_f: Affine matrix for fixed image
            shape_f: (L, W, D) Shape of the fixed image
            shape_m: (L, W, D) Shape of the moving image
        """
        super().__init__()
        self.dim = dim
        self.num_subgrids = num_subgrids
        self.use_checkpoint = use_checkpoint
        self.lmbda = lmbda
        self.weights = w
        # self.align_in_real_world_coords = align_in_real_world_coords
        self.points_f = points_f
        self.points_m = points_m
        self.shape_f = shape_f
        self.shape_m = shape_m

        # Note we flip the order of the points here
        if use_checkpoint:
            self.inverse_theta = cp.checkpoint(self.fit, points_f, points_m, lmbda, w)
        else:
            self.inverse_theta = self.fit(points_f, points_m, lmbda, weights=w)

    def fit_dim(self, c, lmbda, w=None):
        """Assumes last dimension of c contains target points.

          Set up and solve linear system:
            [K + lmbda*I   P] [w] = [v]
            [        P^T   0] [a]   [0]

          If w is provided, solve weighted TPS:
            [K + lmbda*1/diag(w)   P] [w] = [v]
            [                P^T   0] [a]   [0]

          See https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=929618&tag=1,
          Eq. (8)
        Args:
          c: control points and target point (bs, T, d+1)
          lmbda: Lambda values per batch (bs)
        """
        device = c.device
        bs, T = c.shape[0], c.shape[1]
        ctrl, tgt = c[:, :, : self.dim], c[:, :, -1]

        # Build K matrix
        U = TPS.u(TPS.d(ctrl, ctrl))
        if w is not None:
            w = torch.diag_embed(w)
            K = U + torch.reciprocal(w + 1e-6) * lmbda.view(
                bs, 1, 1
            )  # w are weights, TPS expects variances
        else:
            I = torch.eye(T).repeat(bs, 1, 1).float().to(device)
            K = U + I * lmbda.view(bs, 1, 1)

        # Build P matrix
        P = torch.ones((bs, T, self.dim + 1)).float()
        P[:, :, 1:] = ctrl

        # Build v vector
        v = torch.zeros(bs, T + self.dim + 1).float()
        v[:, :T] = tgt

        A = torch.zeros((bs, T + self.dim + 1, T + self.dim + 1)).float()
        A[:, :T, :T] = K
        A[:, :T, -(self.dim + 1) :] = P
        A[:, -(self.dim + 1) :, :T] = P.transpose(1, 2)

        return torch.linalg.solve(A, v)

    @staticmethod
    def d(a, b):
        """Compute pair-wise distances between points.

        Args:
          a: (bs, num_points, d)
          b: (bs, num_points, d)
        Returns:
          dist: (bs, num_points, num_points)
        """
        return torch.sqrt(
            torch.square(a[:, :, None, :] - b[:, None, :, :]).sum(-1) + 1e-6
        )

    @staticmethod
    def u(r):
        """Compute radial basis function."""
        return r**2 * torch.log(r + 1e-6)

    def fit(self, c_src, c_dst, lmbda, weights=None):
        """
        Args:
          c_src: (bs, T, dim)
          c_dst: (bs, T, dim)
          lmbda: (bs)
        """
        device = c_src.device

        cx = torch.cat((c_src, c_dst[..., 0:1]), dim=-1)
        cy = torch.cat((c_src, c_dst[..., 1:2]), dim=-1)
        if self.dim == 3:
            cz = torch.cat((c_src, c_dst[..., 2:3]), dim=-1)

        theta_dx = self.fit_dim(cx, lmbda, w=weights).to(device)
        theta_dy = self.fit_dim(cy, lmbda, w=weights).to(device)
        if self.dim == 3:
            theta_dz = self.fit_dim(cz, lmbda, w=weights).to(device)

        if self.dim == 3:
            return torch.stack((theta_dx, theta_dy, theta_dz), -1)
        else:
            return torch.stack((theta_dx, theta_dy), -1)

    def get_flow_field(
        self,
        grid_shape,
        compute_on_subgrids=False,
    ):
        grid = uniform_norm_grid(grid_shape).to(self.points_f)

        # Flatten the grid to (N x dim) array of voxel coordinates
        grid_flat = grid.reshape(1, -1, self.dim).to(self.points_f)

        if compute_on_subgrids:
            transformed_grid = torch.zeros_like(grid_flat)
            num_points = grid_flat.shape[1]
            chunk_size = num_points // self.num_subgrids
            # Loop through the tensor and process each chunk
            for i in range(self.num_subgrids):
                start_idx = i * chunk_size
                end_idx = (
                    start_idx + chunk_size if i < self.num_subgrids - 1 else num_points
                )
                subgrid_flat = grid_flat[:, start_idx:end_idx, :]
                transformed_grid[:, start_idx:end_idx, :] = (
                    self.get_inverse_transformed_points(subgrid_flat)
                )

        else:
            transformed_grid = self.get_inverse_transformed_points(grid_flat)

        transformed_grid = transformed_grid.reshape(1, *grid_shape[2:], self.dim)

        # Flip because grid_sample expects 'xy' ordering.
        # See make_base_grid_5d()
        # in https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/AffineGridGenerator.cpp
        return transformed_grid.flip(-1)

    def transform_points(self, theta, ctrl, points):
        r"""Evaluate the thin-plate-spline (TPS) surface at xy locations arranged
        in a grid. The TPS surface is a minimum bend interpolation surface defined by
        a set of control points. The function value for a x,y location is given by

          TPS(x,y) := theta[-3] + theta[-2]*x + theta[-1]*y + \sum_t=0,T theta[t] U(x,y,ctrl[t])

        This method computes the TPS value for multiple batches over multiple grid
        locations for 2 surfaces in one go.

        Params
        ------
        theta: Nx(T+3)xd tensor, or Nx(T+2)xd tensor
          Batch size N, T+3 model parameters for T control points in dx and dy.
        ctrl: NxTxd tensor
          T control points in normalized image coordinates [0..1]
        grid: NxHxWx(d+1) tensor
          Grid locations to evaluate with homogeneous 1 in first coordinate.

        Returns
        -------
        z: NxHxWxd tensor
          Function values at each grid location in dx and dy.
        """
        weights, affine = theta[:, : -(self.dim + 1), :], theta[:, -(self.dim + 1) :, :]
        N, T, _ = ctrl.shape
        U = TPS.u(TPS.d(ctrl, points))

        P = torch.ones((N, points.shape[1], self.dim + 1)).float().to(theta.device)
        P[:, :, 1:] = points[:, :, : self.dim]

        # U is NxHxWxT
        b = torch.bmm(U.transpose(1, 2), weights)
        z = torch.bmm(P.view(N, -1, self.dim + 1), affine)
        return z + b

    def get_inverse_transformed_points(self, points):
        # Fit the inverse version of TPS for transforming points
        self.inverse_theta = self.fit(
            self.points_f, self.points_m, self.lmbda, weights=self.weights
        )

        # if self.align_in_real_world_coords:
        #     points = convert_points_norm2real(points, self.aff_f, self.shape_f)

        # Control points in forward case are moving points
        points = self.transform_points(self.inverse_theta, self.points_f, points)

        # if self.align_in_real_world_coords:
        #     points = convert_points_real2norm(points, self.aff_m, self.shape_m)
        return points

    def get_forward_transformed_points(self, points):
        # Fit the forward version of TPS for transforming points
        self.theta = self.fit(
            self.points_m, self.points_f, self.lmbda, weights=self.weights
        )

        # if self.align_in_real_world_coords:
        #     points = convert_points_norm2real(points, self.aff_m, self.shape_m)

        # Control points in forward case are moving points
        points = self.transform_points(self.theta, self.points_m, points)

        # if self.align_in_real_world_coords:
        #     points = convert_points_real2norm(points, self.aff_f, self.shape_f)
        return points


def simple_nms(scores, nms_radius):
    """Fast Non-maximum suppression to remove nearby points"""
    assert nms_radius >= 0

    def max_pool(x):
        return torch.nn.functional.max_pool2d(
            x, kernel_size=nms_radius * 2 + 1, stride=1, padding=nms_radius
        )

    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)

    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))

    return torch.where(max_mask, scores, zeros)


def sample_descriptor(descriptor_map, kpts, bilinear_interp=False):
    """
    :param descriptor_map: BxCxHxW
    :param kpts: list, len=B, each is Nx2 (keypoints) [h,w]
    :param bilinear_interp: bool, whether to use bilinear interpolation
    :return: descriptors: list, len=B, each is NxD
    """
    batch_size, channel, height, width = descriptor_map.shape

    descriptors = []
    for index in range(batch_size):
        kptsi = kpts[index]  # Nx2,(x,y)

        if bilinear_interp:
            descriptors_ = torch.nn.functional.grid_sample(
                descriptor_map[index].unsqueeze(0),
                kptsi.view(1, 1, -1, 2),
                mode="bilinear",
                align_corners=True,
            )[0, :, 0, :]  # CxN
        else:
            kptsi = (kptsi + 1) / 2 * kptsi.new_tensor([[width - 1, height - 1]])
            kptsi = kptsi.long()
            descriptors_ = descriptor_map[index, :, kptsi[:, 1], kptsi[:, 0]]  # CxN

        descriptors_ = torch.nn.functional.normalize(descriptors_, p=2, dim=0)
        descriptors.append(descriptors_.t())

    return descriptors


class DKD_2D(nn.Module):
    def __init__(self, radius=2, top_k=0, scores_th=0.2, n_limit=20000):
        """
        Args:
            radius: soft detection radius, kernel size is (2 * radius + 1)
            top_k: top_k > 0: return top k keypoints
            scores_th: top_k <= 0 threshold mode:  scores_th > 0: return keypoints with
                                                   scores>scores_th else: return keypoints with
                                                   scores > scores.mean()
            n_limit: max number of keypoint in threshold mode
        """
        super().__init__()
        self.radius = radius
        self.top_k = top_k
        self.scores_th = scores_th
        self.n_limit = n_limit
        self.kernel_size = 2 * self.radius + 1
        self.temperature = 0.1  # tuned temperature
        self.unfold = nn.Unfold(kernel_size=self.kernel_size, padding=self.radius)

        # local xy grid
        x = torch.linspace(-self.radius, self.radius, self.kernel_size)
        # (kernel_size*kernel_size) x 2 : (w,h)
        self.hw_grid = torch.stack(torch.meshgrid([x, x])).view(2, -1).t()[:, [1, 0]]

    def detect_keypoints(self, scores_map, sub_pixel=True):
        b, c, h, w = scores_map.shape
        scores_nograd = scores_map.detach()
        # nms_scores = simple_nms(scores_nograd, self.radius)
        nms_scores = simple_nms(scores_nograd, 2)

        # remove border
        nms_scores[:, :, : self.radius + 1, :] = 0
        nms_scores[:, :, :, : self.radius + 1] = 0
        nms_scores[:, :, h - self.radius :, :] = 0
        nms_scores[:, :, :, w - self.radius :] = 0

        # detect keypoints without grad
        if self.top_k > 0:
            topk = torch.topk(nms_scores.view(b, -1), self.top_k)
            indices_keypoints = topk.indices  # B x top_k
        else:
            if self.scores_th > 0:
                masks = nms_scores > self.scores_th
                if masks.sum() == 0:
                    th = scores_nograd.reshape(b, -1).mean(dim=1)  # th = self.scores_th
                    masks = nms_scores > th.reshape(b, 1, 1, 1)
            else:
                th = scores_nograd.reshape(b, -1).mean(dim=1)  # th = self.scores_th
                masks = nms_scores > th.reshape(b, 1, 1, 1)
            masks = masks.reshape(b, -1)

            indices_keypoints = []  # list, B x (any size)
            scores_view = scores_nograd.reshape(b, -1)
            for mask, scores in zip(masks, scores_view, strict=True):
                indices = mask.nonzero(as_tuple=False)[:, 0]
                if len(indices) > self.n_limit:
                    kpts_sc = scores[indices]
                    sort_idx = kpts_sc.sort(descending=True)[1]
                    sel_idx = sort_idx[: self.n_limit]
                    indices = indices[sel_idx]
                indices_keypoints.append(indices)

        keypoints = []
        scoredispersitys = []
        kptscores = []
        if sub_pixel:
            # detect soft keypoints with grad backpropagation
            patches = self.unfold(scores_map)  # B x (kernel**2) x (H*W)
            self.hw_grid = self.hw_grid.to(patches)  # to device
            for b_idx in range(b):
                patch = patches[b_idx].t()  # (H*W) x (kernel**2)
                indices_kpt = indices_keypoints[
                    b_idx
                ]  # one dimension vector, say its size is M
                patch_scores = patch[indices_kpt]  # M x (kernel**2)

                # max is detached to prevent undesired backprop loops in the graph
                max_v = patch_scores.max(dim=1).values.detach()[:, None]
                x_exp = (
                    (patch_scores - max_v) / self.temperature
                ).exp()  # M * (kernel**2), in [0, 1]

                # \frac{ \sum{(i,j) \times \exp(x/T)} }{ \sum{\exp(x/T)} }
                xy_residual = (
                    x_exp @ self.hw_grid / x_exp.sum(dim=1)[:, None]
                )  # Soft-argmax, Mx2

                hw_grid_dist2 = (
                    torch.norm(
                        (self.hw_grid[None, :, :] - xy_residual[:, None, :])
                        / self.radius,
                        dim=-1,
                    )
                    ** 2
                )
                scoredispersity = (x_exp * hw_grid_dist2).sum(dim=1) / x_exp.sum(dim=1)

                # compute result keypoints
                keypoints_xy_nms = torch.stack(
                    [indices_kpt % w, indices_kpt // w], dim=1
                )  # Mx2
                keypoints_xy = keypoints_xy_nms + xy_residual
                keypoints_xy = (
                    keypoints_xy / keypoints_xy.new_tensor([w - 1, h - 1]) * 2 - 1
                )  # (w,h) -> (-1~1,-1~1)

                kptscore = torch.nn.functional.grid_sample(
                    scores_map[b_idx].unsqueeze(0),
                    keypoints_xy.view(1, 1, -1, 2),
                    mode="bilinear",
                    align_corners=True,
                )[0, 0, 0, :]  # CxN

                keypoints.append(keypoints_xy)
                scoredispersitys.append(scoredispersity)
                kptscores.append(kptscore)
        else:
            for b_idx in range(b):
                indices_kpt = indices_keypoints[
                    b_idx
                ]  # one dimension vector, say its size is M
                keypoints_xy_nms = torch.stack(
                    [indices_kpt % w, indices_kpt // w], dim=1
                )  # Mx2
                keypoints_xy = (
                    keypoints_xy_nms / keypoints_xy_nms.new_tensor([w - 1, h - 1]) * 2
                    - 1
                )  # (w,h) -> (-1~1,-1~1)
                kptscore = torch.nn.functional.grid_sample(
                    scores_map[b_idx].unsqueeze(0),
                    keypoints_xy.view(1, 1, -1, 2),
                    mode="bilinear",
                    align_corners=True,
                )[0, 0, 0, :]  # CxN
                keypoints.append(keypoints_xy)
                scoredispersitys.append(None)
                kptscores.append(kptscore)

        return keypoints, scoredispersitys, kptscores

    def forward(self, scores_map, descriptor_map, sub_pixel=False):
        """
        :param scores_map:  Bx1xHxW
        :param descriptor_map: BxCxHxW
        :param sub_pixel: whether to use sub-pixel keypoint detection
        :return: kpts: list[Nx2,...]; kptscores: list[N,....] normalised position: -1.0 ~ 1.0
        """
        keypoints, scoredispersitys, kptscores = self.detect_keypoints(
            scores_map, sub_pixel
        )

        descriptors = sample_descriptor(descriptor_map, keypoints, sub_pixel)

        # keypoints: B M 2
        # descriptors: B M D
        # scoredispersitys:
        return keypoints, descriptors, kptscores, scoredispersitys
