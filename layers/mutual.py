import torch
import torch.nn as nn
import torch.nn.functional as nnf
from einops import rearrange


class MutualHead(nn.Module):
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
        )
        y = rearrange(
            y,
            "(b k) head (d h w) c -> (b k) (head c) d h w",
            k=self.num_keypoints,
            head=self.num_heads,
            d=D // 2,
            h=H // 2,
            w=W // 2,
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
