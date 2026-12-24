import torch
import torch.nn as nn


class SpatialMoments(nn.Module):
    def __init__(
        self,
        in_shape,
        return_variance=False,
        variance_type="anisotropic",
        **kwargs,
    ):
        """This function takes in a NON-NEGATIVE torch tensor of shape [B, C, *], where * is the
        field of view. The function returns the spatial moments of orders 1 (center of mass) and
        optionally order 2 (covariance matrix) of each channel.
        Output tensors have shape [B, C, 3] for centers of mass and [B, C] (isotropic) or
        [B, C, n_dims, n_dims] (anisotropic) for order 2 moments.

        :param input_shape: list representing the shape of inputs (without batch dimension) [C, *]
        :param return_variance: whether to return an additional output tensor with the
            variance/covariance matrix of each input channel. The shape of the returned variance
            depends on the type (see variance_type below).
        :param variance_type: one of ['isotropic', 'anisotropic']. If isotropic, we return tensor
            [B, C] with only one variance for all dimensions. If anisotropic, we return a covariance
            matrix of size [B, C, n_dims, n_dims].
        :param make_channels_probabilistic: whether to make probabilistic each channel of the input
            tensor (i.e. values in [0, 1] and sum to 1).
        """

        super().__init__(**kwargs)

        # initialization
        self.shape_non_chan = in_shape
        self.num_dims = len(in_shape)
        self.return_variance = return_variance
        self.variance_type = variance_type

        # build coordinates
        # [1, 1, D] * num_dims
        # self.coord_list = [torch.arange(0, ss)[None, None] for ss in self.shape_non_chan]
        _max_ss = max(in_shape)
        self.coord_list = [
            torch.linspace(-ss / _max_ss, ss / _max_ss, ss)[None, None]
            for ss in self.shape_non_chan
        ]
        # self.coord_list = [torch.linspace(-1, 1, ss)[None, None] for ss in self.shape_non_chan]

        # make probabilistic
        self.act = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C = x.shape[:2]
        device = x.device
        # renormalise if necessary
        x = self.act(x.view(B, C, -1))
        x = torch.reshape(x, (B, C, *self.shape_non_chan))
        # get mean coordinates, weighted by the tensor values
        means_by_channel = []
        for d in range(self.num_dims):
            coord = self.coord_list[d]
            if self.num_dims == 1:
                x_sum = x
            else:
                x_sum = torch.sum(
                    x, dim=[i for i in range(2, 2 + self.num_dims) if i - 2 != d]
                )
            mean_by_channel = torch.sum(x_sum * coord, dim=-1)  # [B, C, 1]
            means_by_channel.append(mean_by_channel)
        means_by_channel = torch.stack(means_by_channel, dim=-1)  # [B, C, num_dims]

        if not self.return_variance:
            return means_by_channel  # [B, C, n_dims]
        else:
            stds_by_channel = []
            for d in range(self.num_dims):
                coord = self.coord_list[d]  # [1, 1, size]
                mean_by_channel = means_by_channel[..., d : d + 1]  # [B, C, 1]
                stds_by_channel.append(coord - mean_by_channel)  # [B, C, size]
            if self.variance_type == "isotropic":
                vars_by_channel = []
                for i in range(self.num_dims):
                    if self.num_dims == 1:
                        x_sum = x
                    else:
                        x_sum = x.sum(
                            dim=[j for j in range(2, 2 + self.num_dims) if j - 2 != i]
                        )  # [B, C, size]
                    x_var = x_sum * (stds_by_channel[i] ** 2)  # [B, C, size]
                    x_var = torch.sum(x_var, dim=-1, keepdim=True)  # [B, C, 1]
                    vars_by_channel.append(x_var)
                var_by_channel = torch.mean(
                    torch.cat(vars_by_channel, dim=-1), dim=-1
                )  # [B, C]
            else:
                var_by_channel = torch.zeros(B, C, self.num_dims, self.num_dims).to(
                    device
                )
                for i in range(self.num_dims):
                    std_i = torch.unsqueeze(stds_by_channel[i], -1)  # [B, C, size_i, 1]
                    for j in range(i, self.num_dims):
                        std_j = torch.unsqueeze(
                            stds_by_channel[j], -2
                        )  # [B, C, 1, size_j]
                        if i == j:
                            if self.num_dims == 1:
                                x_sum = x
                            else:
                                x_sum = torch.sum(
                                    x,
                                    dim=[
                                        k
                                        for k in range(2, 2 + self.num_dims)
                                        if k - 2 != i
                                    ],
                                )  # [B, C, size_i]
                            x_var = x_sum * (std_i.squeeze(-1) ** 2)  # [B, C, size_i]
                            x_var = torch.sum(x_var, dim=-1)  # [B, C]
                            var_by_channel[:, :, i, j] = x_var
                        else:
                            std_ij = torch.matmul(
                                std_i, std_j
                            )  # [B, C, size_i, size_j]
                            if self.num_dims <= 2:
                                x_sum = x
                            else:
                                x_sum = x.sum(
                                    dim=[
                                        k
                                        for k in range(2, 2 + self.num_dims)
                                        if k - 2 != i and k - 2 != j
                                    ]
                                )  # [B, C, size_i, size_j]
                            x_var = torch.sum(x_sum * std_ij, dim=(-2, -1))  # [B, C]
                            var_by_channel[:, :, i, j] = x_var
                            var_by_channel[:, :, j, i] = x_var

            return means_by_channel, var_by_channel

    def to(self, *args, **kwargs):
        self = super().to(*args, **kwargs)
        for i in range(len(self.coord_list)):
            self.coord_list[i] = self.coord_list[i].to(*args, **kwargs)
        return self


class CenterOfMass2d(nn.Module):
    def __init__(self, indexing="ij") -> None:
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
        # img = nnf.relu(img)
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
    def __init__(self, indexing="ij") -> None:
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
        # img = nnf.relu(img)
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
