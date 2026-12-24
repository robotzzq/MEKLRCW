import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as nnf
import torch.utils.checkpoint as cp
from einops import rearrange
from torch import amp

sys.path.append(os.path.join(os.getcwd()))

import layers.positional_embedding as pos_embed
from layers.conv import DoubleConv, ResBlock, SingleConv
from layers.keypoint import AffineEstimation
from layers.spatial_moments import SpatialMoments
from layers.updown_sample import InterpolateUpsampling


class Encoder(nn.Module):
    """
    A single module from the encoder path consisting of the optional max
    pooling layer (one may specify the MaxPool kernel_size to be different
    from the standard (2,2,2), e.g. if the volumetric data is anisotropic
    (make sure to use complementary scale_factor in the decoder path) followed by
    a basic module (DoubleConv or ResNetBlock).

    Args:
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        conv_kernel_size (int or tuple): size of the convolving kernel
        apply_pooling (bool): if True use MaxPool3d before DoubleConv
        pool_kernel_size (int or tuple): the size of the window
        pool_type (str): pooling layer: 'max' or 'avg'
        basic_module(nn.Module): either ResNetBlock or DoubleConv
        conv_layer_order (string): determines the order of layers
            in `DoubleConv` module. See `DoubleConv` for more info.
        padding (int or tuple): add zero-padding added to all three sides of the input
    """

    def __init__(
        self,
        num_dims,
        in_channels,
        out_channels,
        downsample_type="max",
        downsample_scale_factor=2,
        conv_type="double",
        conv_kernel_size=3,
        conv_stride=1,
        conv_padding=1,
        norm_type="InstanceNorm",
        act_type="ReLU",
        **kwargs,
    ):
        super().__init__()
        assert downsample_type in ["max", "avg", None]
        assert conv_type in ["single", "double", "res"]
        if downsample_type is None:
            self.pooling = None
        else:
            if downsample_type == "max":
                Pool = getattr(nn, f"MaxPool{num_dims:d}d")
            elif downsample_type == "avg":
                Pool = getattr(nn, f"AvgPool{num_dims:d}d")
            else:
                raise ValueError(f"Downsample type {downsample_type} is not supported.")
            self.pooling = Pool(kernel_size=downsample_scale_factor)

        if conv_type == "single":
            self.basic_module = SingleConv(
                num_dims,
                in_channels,
                out_channels,
                kernel_size=conv_kernel_size,
                stride=conv_stride,
                padding=conv_padding,
                norm_type=norm_type,
                act_type=act_type,
                **kwargs,
            )
        elif conv_type == "double":
            self.basic_module = DoubleConv(
                num_dims,
                in_channels,
                out_channels,
                kernel_size=conv_kernel_size,
                stride=conv_stride,
                padding=conv_padding,
                norm_type=norm_type,
                act_type=act_type,
                **kwargs,
            )
        elif conv_type == "res":
            self.basic_module = ResBlock(
                num_dims,
                in_channels,
                out_channels,
                kernel_size=conv_kernel_size,
                stride=conv_stride,
                padding=conv_padding,
                norm_type=norm_type,
                act_type=act_type,
                **kwargs,
            )
        else:
            raise ValueError(f"Convolution type {conv_type} is not supported.")

    def forward(self, x):
        if self.pooling is not None:
            x = self.pooling(x)
        x = self.basic_module(x)
        return x


class Decoder(nn.Module):
    """
    A single module for decoder path consisting of the upsampling layer
    (either learned ConvTranspose3d or nearest neighbor interpolation)
    followed by a basic module (DoubleConv or ResNetBlock).

    Args:
        in_channels (int): number of input channels
        out_channels (int): number of output channels
        conv_kernel_size (int or tuple): size of the convolving kernel
        scale_factor (tuple): used as the multiplier for the image H/W/D in
            case of nn.Upsample or as stride in case of ConvTranspose3d, must
            reverse the MaxPool3d operation from the corresponding encoder
        basic_module(nn.Module): either ResNetBlock or DoubleConv
        conv_layer_order (string): determines the order of layers
            in `DoubleConv` module. See `DoubleConv` for more info.
        num_groups (int): number of groups for the GroupNorm
        padding (int or tuple): add zero-padding added to all three sides of
            the input
        upsample (bool): should the input be upsampled
    """

    def __init__(
        self,
        num_dims,
        in_channels,
        out_channels,
        upsample_type="interpolate",
        upscale_factor=2,
        conv_type="double",
        conv_kernel_size=3,
        conv_stride=1,
        conv_padding=1,
        norm_type="InstanceNorm",
        act_type="ReLU",
        **kwargs,
    ):
        super().__init__()
        assert upsample_type in ["interpolate", "convtranspose", None]
        assert conv_type in ["single", "double", "res"]

        if upsample_type == "interpolate":
            self.upsampling = InterpolateUpsampling(upscale_factor, mode="nearest")
        elif upsample_type == "convtranspose":
            Upsample = getattr(nn, f"ConvTranspose{num_dims:d}d")
            self.upsampling = nn.Sequential(
                Upsample(
                    in_channels,
                    in_channels,
                    kernel_size=2,
                    stride=upscale_factor,
                    padding=0,
                ),
                nn.ReLU(),
            )
        else:
            self.upsampling = None

        if conv_type == "single":
            self.basic_module = SingleConv(
                num_dims,
                in_channels,
                out_channels,
                kernel_size=conv_kernel_size,
                stride=conv_stride,
                padding=conv_padding,
                norm_type=norm_type,
                act_type=act_type,
                **kwargs,
            )
        elif conv_type == "double":
            self.basic_module = DoubleConv(
                num_dims,
                in_channels,
                out_channels,
                kernel_size=conv_kernel_size,
                stride=conv_stride,
                padding=conv_padding,
                norm_type=norm_type,
                act_type=act_type,
                **kwargs,
            )
        elif conv_type == "res":
            self.basic_module = ResBlock(
                num_dims,
                in_channels,
                out_channels,
                kernel_size=conv_kernel_size,
                stride=conv_stride,
                padding=conv_padding,
                norm_type=norm_type,
                act_type=act_type,
                **kwargs,
            )
        else:
            raise ValueError(f"Convolution type {conv_type} is not supported.")

    def forward(self, x):
        if self.upsampling is not None:
            x = self.upsampling(x)
        x = self.basic_module(x)
        return x


class CrossBranchSemanticAlignment(nn.Module):
    def __init__(self, in_channels, num_heads, num_keypoints):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.num_heads = num_heads
        out_channels = 3 * num_keypoints * num_heads
        # self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=2,  # 1
            padding=1,
        )
        self.project_out = nn.Conv3d(num_heads, 1, 1)

        self.upsampling = nn.Upsample(scale_factor=2, mode="trilinear")
        self.ffn = nn.Sequential(
            nn.Conv3d(num_keypoints, num_keypoints, 3, 1, 1, groups=num_keypoints),
            nn.ReLU(),
            nn.Conv3d(num_keypoints, num_keypoints, 3, 1, 1, groups=num_keypoints),
            nn.Sigmoid(),
            # nn.Tanh(),
        )

    def forward(self, x, y):
        B, _, D, H, W = x.shape

        x_qkv = self.qkv(x)
        y_qkv = self.qkv(y)

        x_q, x_k, x_v = torch.chunk(x_qkv, dim=1, chunks=3)
        y_q, y_k, y_v = torch.chunk(y_qkv, dim=1, chunks=3)

        # [B, K, head, C, D, H, W] -> [B*K, head, D*H*W, C]
        x_q = rearrange(
            x_q,
            "b (k head c) d h w -> (b k) head (d h w) c",
            k=self.num_keypoints,
            head=self.num_heads,
        )
        x_k = rearrange(
            x_k,
            "b (k head c) d h w -> (b k) head (d h w) c",
            k=self.num_keypoints,
            head=self.num_heads,
        )
        x_v = rearrange(
            x_v,
            "b (k head c) d h w -> (b k) head (d h w) c",
            k=self.num_keypoints,
            head=self.num_heads,
        )
        y_q = rearrange(
            y_q,
            "b (k head c) d h w -> (b k) head (d h w) c",
            k=self.num_keypoints,
            head=self.num_heads,
        )
        y_k = rearrange(
            y_k,
            "b (k head c) d h w -> (b k) head (d h w) c",
            k=self.num_keypoints,
            head=self.num_heads,
        )
        y_v = rearrange(
            y_v,
            "b (k head c) d h w -> (b k) head (d h w) c",
            k=self.num_keypoints,
            head=self.num_heads,
        )

        # normalize
        x_q = nnf.normalize(x_q, dim=-1)
        x_k = nnf.normalize(x_k, dim=-1)
        y_q = nnf.normalize(y_q, dim=-1)
        y_k = nnf.normalize(y_k, dim=-1)

        # compute attention
        attn_xy = x_q @ y_k.transpose(
            -2, -1
        )  # * self.temperature  # [B*K, head, D*H*W, D*H*W]
        attn_xy = attn_xy.softmax(dim=-1)  # [B*K, head, D*H*W, D*H*W]
        x = attn_xy @ y_v  # [B*K, head, D*H*W, C]

        attn_yx = y_q @ x_k.transpose(
            -2, -1
        )  # * self.temperature  # [B*K, head, D*H*W, D*H*W]
        attn_yx = attn_yx.softmax(dim=-1)  # [B*K, head, D*H*W, D*H*W]
        y = attn_yx @ x_v  # [B*K, head, D*H*W, C]

        # merge heads
        x = rearrange(
            x,
            "(b k) head (d h w) c -> (b k) (head c) d h w",
            k=self.num_keypoints,
            head=self.num_heads,
            d=D // 2,
            h=H // 2,
            w=W // 2,
            # d=D,
            # h=H,
            # w=W,
        )
        y = rearrange(
            y,
            "(b k) head (d h w) c -> (b k) (head c) d h w",
            k=self.num_keypoints,
            head=self.num_heads,
            d=D // 2,
            h=H // 2,
            w=W // 2,
            # d=D,
            # h=H,
            # w=W,
        )
        x = self.project_out(x)
        y = self.project_out(y)

        x = rearrange(
            x,
            "(b k) c d h w -> b (k c) d h w",
            k=self.num_keypoints,
        )
        y = rearrange(
            y,
            "(b k) c d h w -> b (k c) d h w",
            k=self.num_keypoints,
        )

        x, y = self.upsampling(x), self.upsampling(y)
        x, y = self.ffn(x), self.ffn(y)
        return x, y


class UNet(nn.Module):
    def __init__(
        self,
        in_shape=None,
        in_channels=1,
        feat_maps=None,
        skip_connect="cat",
        downsample_type="max",
        enc_conv_type="res",
        upsample_type="interpolate",
        dec_conv_type="res",
        norm_type="BatchNorm",
        act_type="ReLU",
        use_checkpoint=False,
        **kwargs,
    ):
        """ProKeyMorph pipeline in a single module. Used for training.

        :param num_keypoints: Number of keypoints
        :param keypoint_extractor: Keypoint extractor
        :param max_train_keypoints: Maximum number of keypoints to use during
            training
        """
        super().__init__()
        assert skip_connect in ["cat", "add"]
        self.in_shape = in_shape
        self.num_dims = len(in_shape)
        self.in_channels = in_channels
        self.feat_maps = feat_maps
        self.skip_connect = skip_connect
        self.downsample_type = downsample_type
        self.enc_conv_type = enc_conv_type
        self.upsample_type = upsample_type
        self.dec_conv_type = dec_conv_type
        self.norm_type = norm_type
        self.act_type = act_type
        self.use_checkpoint = use_checkpoint
        self.kwargs = kwargs

        self.create_encoders()
        self.create_decoders()

    def create_encoders(self, **kwargs):
        encoders = []
        for i, out_channels in enumerate(self.feat_maps):
            if i == 0:
                encoders.append(
                    Encoder(
                        self.num_dims,
                        self.in_channels,
                        out_channels,
                        downsample_type=None,
                        conv_type=self.enc_conv_type,
                        norm_type=self.norm_type,
                        act_type=self.act_type,
                        **self.kwargs,
                    )
                )
            else:
                encoders.append(
                    Encoder(
                        self.num_dims,
                        self.feat_maps[i - 1],
                        out_channels,
                        downsample_type=self.downsample_type,
                        conv_type=self.enc_conv_type,
                        norm_type=self.norm_type,
                        act_type=self.act_type,
                        **self.kwargs,
                    )
                )
        self.encoders = nn.ModuleList(encoders)

    def create_skip_heads(self, **kwargs):
        skip_heads = []
        rev_feat_maps = list(reversed(self.feat_maps))
        for i in range(len(rev_feat_maps)):
            in_channels = rev_feat_maps[i]
            if i == 0:
                skip_heads.append(None)
            else:
                # Conv = getattr(nn, f"Conv{self.num_dims:d}d")
                if self.skip_connect == "add":
                    out_channels = in_channels
                else:
                    out_channels = in_channels // 2
                skip_heads.append(
                    SingleConv(
                        self.num_dims,
                        in_channels,
                        out_channels,
                        1,
                        1,
                        0,
                        norm_type=self.norm_type,
                    )
                )
        self.skip_heads = nn.ModuleList(skip_heads)

    def create_decoders(self, **kwargs):
        decoders = []
        rev_feat_maps = list(reversed(self.feat_maps))
        for i in range(len(rev_feat_maps)):
            if i == 0 or self.skip_connect == "add":
                in_channels = rev_feat_maps[i]
            else:
                # in_channels = rev_feat_maps[i] + rev_feat_maps[i] // 2
                in_channels = rev_feat_maps[i] * 2
            if i != len(rev_feat_maps) - 1:
                decoders.append(
                    Decoder(
                        self.num_dims,
                        in_channels,
                        rev_feat_maps[i + 1],
                        upsample_type=self.upsample_type,
                        conv_type=self.dec_conv_type,
                        norm_type=self.norm_type,
                        act_type=self.act_type,
                        **self.kwargs,
                    )
                )
            else:
                decoders.append(None)
        self.decoders = nn.ModuleList(decoders)

    def encode(self, x, **kwargs):
        assert x.shape[1] == 1, "Image channel must be 1"
        x_enc_feats = []
        for encoder in self.encoders:
            if self.use_checkpoint:
                x = cp.checkpoint(encoder, x, use_reentrant=False)
            else:
                x = encoder(x)
            x_enc_feats.insert(0, x)
        return x_enc_feats

    def forward(self, x, **kwargs):
        return self.segment(self, x)


class TriKeyMorph(UNet):
    def __init__(
        self,
        in_shape=None,
        in_channels=1,
        feat_maps=None,
        num_keypoints=None,
        # use_keypoints=None,
        num_cross_branch_heads=None,
        pos_types=None,
        skip_connect="cat",
        downsample_type="max",
        enc_conv_type="res",
        upsample_type="interpolate",
        dec_conv_type="res",
        norm_type="InstanceNorm",
        act_type="ReLU",
        keypoints_act_type="ReLU",
        weight_keypoints="power",
        use_checkpoint=False,
        **kwargs,
    ):
        """TriKeyMorph pipeline in a single module. Used for training.

        :param num_keypoints: Number of keypoints
        :param num_cross_branch_heads: Number of cross-branch heads
        :param coord_aware_enable: Whether to enable coord-aware attention
        """
        super().__init__(
            in_shape=in_shape,
            in_channels=in_channels,
            feat_maps=feat_maps,
            skip_connect=skip_connect,
            downsample_type=downsample_type,
            enc_conv_type=enc_conv_type,
            upsample_type=upsample_type,
            dec_conv_type=dec_conv_type,
            norm_type=norm_type,
            act_type=act_type,
            use_checkpoint=use_checkpoint,
            **kwargs,
        )
        self.num_keypoints = num_keypoints
        self.num_cross_branch_heads = num_cross_branch_heads
        self.pos_types = pos_types
        self.keypoints_act_type = keypoints_act_type
        self.weight_keypoints = weight_keypoints
        self.id_mat = torch.unsqueeze(torch.eye(self.num_dims + 1), 0)

        self.create_keypoint_heads()
        self.create_spatial_moments()
        self.create_pos_embeddings()
        self.create_pos_gates()
        self.create_cross_branch_heads()
        self.aff_estimator = AffineEstimation(self.num_dims)

    def weight_by_variance(self, feat1, feat2):
        feat1, feat2 = nnf.relu(feat1), nnf.relu(feat2)
        if self.num_dims == 2:
            var1 = torch.var(feat1, dim=(2, 3))
            var2 = torch.var(feat2, dim=(2, 3))
        else:
            var1 = torch.var(feat1, dim=(2, 3, 4))
            var2 = torch.var(feat2, dim=(2, 3, 4))

        # Higher var -> lower weight
        # Lower var -> higher weight
        weights1 = 1 / (self.scales * var1 + self.biases)
        weights2 = 1 / (self.scales * var2 + self.biases)

        # Aggregate variances of moving and fixed heatmaps
        weights = weights1 * weights2

        # Return normalized weights
        return weights / weights.sum(dim=1, keepdim=True)

    def weight_by_power(self, feat1, feat2):
        feat1, feat2 = nnf.relu(feat1), nnf.relu(feat2)
        bs, n_ch = feat1.shape[0], feat1.shape[1]
        feat1 = feat1.reshape(bs, n_ch, -1)  # [B, C, D*H*W]
        feat2 = feat2.reshape(bs, n_ch, -1)  # [B, C, D*H*W]

        # Higher power -> higher weight
        power1 = feat1.sum(dim=-1)  # [B, C]
        power2 = feat2.sum(dim=-1)  # [B, C]

        # Aggregate power of moving and fixed heatmaps
        weights = power1 * power2  # [B, C]

        # Return normalized weights
        return weights / (weights.sum(dim=1, keepdim=True) + 1e-8)  # [B, C]

    # def topk_mask(self, x, k):
    #     _, topk_indices = torch.topk(x, k, dim=1)  # shape [B, k]
    #     mask = torch.zeros_like(x, dtype=torch.float32)
    #     mask.scatter_(dim=1, index=topk_indices, value=1.0)
    #     return mask

    @staticmethod
    def affine_transform(
        x: torch.Tensor,
        affine_mat: torch.Tensor,
        mode: str = "bilinear",
        padding_mode: str = "zeros",
        align_corners: bool = False,
    ) -> torch.Tensor:
        grid = nnf.affine_grid(
            affine_mat,
            x.shape,
            align_corners=align_corners,
        )
        affined = nnf.grid_sample(
            x,
            grid,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
        )
        return affined

    def create_keypoint_heads(self, **kwargs):
        keypoint_heads = []
        rev_feat_maps = list(reversed(self.feat_maps))
        for i in range(len(rev_feat_maps)):
            # keypoint heads
            if self.num_keypoints[i] is not None:
                Conv = getattr(nn, f"Conv{self.num_dims:d}d")
                Key_Act = getattr(nn, self.keypoints_act_type)
                if i == 0 or self.skip_connect == "add":
                    in_channels = rev_feat_maps[i]
                else:
                    in_channels = rev_feat_maps[i] * 2
                keypoint_heads.append(
                    nn.Sequential(
                        Conv(in_channels, self.num_keypoints[i], 1, 1, 0),
                        Key_Act(inplace=False),
                    )
                )
            else:
                keypoint_heads.append(None)

        self.keypoint_heads = nn.ModuleList(keypoint_heads)

    def create_cross_branch_heads(self, **kwargs):
        cross_branch_heads = []
        rev_feat_maps = list(reversed(self.feat_maps))
        for i in range(len(rev_feat_maps)):
            # cross-branch heads
            if self.num_cross_branch_heads[i] is not None:
                if i == 0 or self.skip_connect == "add":
                    in_channels = rev_feat_maps[i]
                else:
                    in_channels = rev_feat_maps[i] * 2
                cross_branch_heads.append(
                    CrossBranchSemanticAlignment(
                        in_channels,
                        self.num_cross_branch_heads[i],
                        self.num_keypoints[i],
                    )
                )
            else:
                cross_branch_heads.append(None)
        self.cross_branch_heads = nn.ModuleList(cross_branch_heads)

    def create_spatial_moments(self, **kwargs):
        spatial_moments = []
        num_levels = len(self.feat_maps)
        for i in range(len(self.feat_maps)):
            # keypoint heads
            if self.num_keypoints[i] is not None:
                in_shape = [s // (2 ** (num_levels - 1 - i)) for s in self.in_shape]
                spatial_moments.append(
                    SpatialMoments(
                        in_shape, return_variance=True, variance_type="anisotropic"
                    )
                )
            else:
                spatial_moments.append(None)

        self.spatial_moments = nn.ModuleList(spatial_moments)

    def create_pos_embeddings(self, **kwargs):
        pos_embeddings = []
        rev_feat_maps = list(reversed(self.feat_maps))
        num_levels = len(self.feat_maps)
        for i in range(len(rev_feat_maps)):
            pos_type = self.pos_types[i]
            if pos_type is not None:
                in_shape = [s // (2 ** (num_levels - 1 - i)) for s in self.in_shape]
                PosEmb = getattr(pos_embed, f"{pos_type}{self.num_dims:d}d")
                if i == 0 or self.skip_connect == "add":
                    in_channels = rev_feat_maps[i]
                else:
                    in_channels = rev_feat_maps[i] * 2
                pos_embeddings.append(PosEmb(in_channels, *in_shape))
            else:
                pos_embeddings.append(None)

        self.pos_embeddings = nn.ModuleList(pos_embeddings)

    def create_pos_gates(self, **kwargs):
        pos_gates = []
        rev_feat_maps = list(reversed(self.feat_maps))
        for i in range(len(rev_feat_maps)):
            pos_type = self.pos_types[i]
            if pos_type is not None:
                if i == 0 or self.skip_connect == "add":
                    in_channels = rev_feat_maps[i]
                else:
                    in_channels = rev_feat_maps[i] * 2
                pos_gates.append(
                    nn.Sequential(
                        SingleConv(
                            self.num_dims, in_channels * 2, in_channels * 2, 3, 1, 1
                        ),
                        SingleConv(
                            self.num_dims,
                            in_channels * 2,
                            in_channels,
                            1,
                            1,
                            0,
                            act_type="Tanh",
                        ),
                    )
                )
            else:
                pos_gates.append(None)

        self.pos_gates = nn.ModuleList(pos_gates)

    def decode_register(self, x_feats, y_feats, **kwargs):
        x, y = x_feats[0], y_feats[0]  # [B, C, (D), H, W]
        accum_affine_mat = self.id_mat
        accum_affine_mat = accum_affine_mat.repeat(x.shape[0], 1, 1)
        inv_accum_affine_mat = torch.linalg.pinv(accum_affine_mat)

        level_x_feats, level_y_feats = [], []
        level_x_means, level_y_means, level_x_vars, level_y_vars = [], [], [], []
        level_affine_mats = []
        for i in range(len(self.feat_maps)):
            x_skip_feat, y_skip_feat = x_feats[i], y_feats[i]
            if i != 0:
                y_skip_feat = self.affine_transform(
                    y_skip_feat,
                    inv_accum_affine_mat[:, :-1, :],
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )
                if self.skip_connect == "add":
                    x = x + x_skip_feat
                    y = y + y_skip_feat
                else:
                    x = torch.cat((x, x_skip_feat), dim=1)
                    y = torch.cat((y, y_skip_feat), dim=1)

            # k = self.use_keypoints[i]
            pos_embedding, pos_gate = self.pos_embeddings[i], self.pos_gates[i]
            keypoint_head, cross_branch_head = (
                self.keypoint_heads[i],
                self.cross_branch_heads[i],
            )
            spatial_moment, decoder = self.spatial_moments[i], self.decoders[i]

            # keypoint alignment
            if keypoint_head is not None:
                # positional gating
                if pos_embedding is not None:
                    x_pos, y_pos = pos_embedding(), pos_embedding()
                    xx, yy = torch.cat((x, x_pos), dim=1), torch.cat((y, y_pos), dim=1)
                    if self.use_checkpoint:
                        x_pos_gate = cp.checkpoint(pos_gate, xx, use_reentrant=False)
                        y_pos_gate = cp.checkpoint(pos_gate, yy, use_reentrant=False)
                        x_feat = cp.checkpoint(
                            keypoint_head, x * x_pos_gate, use_reentrant=False
                        )
                        y_feat = cp.checkpoint(
                            keypoint_head, y * y_pos_gate, use_reentrant=False
                        )
                    else:
                        x_pos_gate, y_pos_gate = pos_gate(xx), pos_gate(yy)
                        x_feat = keypoint_head(x * x_pos_gate)
                        y_feat = keypoint_head(y * y_pos_gate)
                else:
                    if self.use_checkpoint:
                        x_feat = cp.checkpoint(keypoint_head, x, use_reentrant=False)
                        y_feat = cp.checkpoint(keypoint_head, y, use_reentrant=False)
                    else:
                        x_feat, y_feat = keypoint_head(x), keypoint_head(y)

                if cross_branch_head is not None:
                    if self.use_checkpoint:
                        x_mutual, y_mutual = cp.checkpoint(
                            cross_branch_head, x, y, use_reentrant=False
                        )
                    else:
                        x_mutual, y_mutual = cross_branch_head(x, y)

                    x_feat = x_feat * x_mutual
                    y_feat = y_feat * y_mutual

                level_x_feats.append(x_feat)
                level_y_feats.append(y_feat)

                if self.weight_keypoints == "power":
                    weights = self.weight_by_power(x_feat, y_feat)
                elif self.weight_keypoints == "variance":
                    weights = self.weight_by_variance(x_feat, y_feat)
                else:
                    weights = None

                # if (weights is not None) and (k is not None):
                #     weights = self.topk_mask(weights, k)

                if self.use_checkpoint:
                    x_means, x_vars = cp.checkpoint(
                        spatial_moment, x_feat, use_reentrant=False
                    )
                    y_means, y_vars = cp.checkpoint(
                        spatial_moment, y_feat, use_reentrant=False
                    )
                else:
                    x_means, x_vars = spatial_moment(x_feat)
                    y_means, y_vars = spatial_moment(y_feat)

                level_x_means.append(x_means)
                level_y_means.append(y_means)
                level_x_vars.append(x_vars)
                level_y_vars.append(y_vars)

                with amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=False,
                ):
                    affine_mat = self.aff_estimator(y_means, x_means, weights)
                    accum_affine_mat = torch.bmm(affine_mat, accum_affine_mat)
                    level_affine_mats.append(accum_affine_mat)
                    inv_affine_mat = torch.linalg.pinv(affine_mat)
                    inv_accum_affine_mat = torch.linalg.pinv(accum_affine_mat)
                y = self.affine_transform(
                    y,
                    inv_affine_mat[:, :-1, :],
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )

            else:
                level_x_feats.append(None)
                level_y_feats.append(None)
                level_x_means.append(None)
                level_x_vars.append(None)
                level_y_means.append(None)
                level_y_vars.append(None)
                level_affine_mats.append(None)

            # decode
            if decoder is not None:
                if self.use_checkpoint:
                    x = cp.checkpoint(decoder, x, use_reentrant=False)
                    y = cp.checkpoint(decoder, y, use_reentrant=False)
                else:
                    x, y = decoder(x), decoder(y)

        return (
            level_x_feats,
            level_y_feats,
            level_x_means,
            level_y_means,
            level_x_vars,
            level_y_vars,
            level_affine_mats,
        )

    def forward(self, img_f, img_m, **kwargs):
        """Forward pass for one mini-batch step.

        :param img_f, img_m: Fixed and moving images
        :param transform_type: str or tuple of str of keypoint alignment types.
            Used for finding registrations for multiple alignment types in one
            forward pass, without having to extract keypoints every time.

        :return res: Dictionary of results
        """

        assert img_f.shape[1] == 1, "Image channel must be 1"
        assert img_m.shape[1] == 1, "Image channel must be 1"

        x, y = img_f, img_m
        x_feats, y_feats = self.encode(x), self.encode(y)
        (
            level_x_feats,
            level_y_feats,
            level_x_means,
            level_y_means,
            level_x_vars,
            level_y_vars,
            level_affine_mats,
        ) = self.decode_register(x_feats, y_feats)

        return (
            level_x_feats,
            level_y_feats,
            level_x_means,
            level_y_means,
            level_x_vars,
            level_y_vars,
            level_affine_mats,
        )

    def to(self, *args, **kwargs):
        self = super().to(*args, **kwargs)
        self.id_mat = self.id_mat.to(*args, **kwargs)
        for i in range(len(self.spatial_moments)):
            if self.spatial_moments[i] is not None:
                self.spatial_moments[i] = self.spatial_moments[i].to(*args, **kwargs)
        for i in range(len(self.pos_embeddings)):
            if self.pos_embeddings[i] is not None:
                self.pos_embeddings[i] = self.pos_embeddings[i].to(*args, **kwargs)

        return self
