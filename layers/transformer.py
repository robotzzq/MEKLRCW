import torch
import torch.nn as nn


class OverlapPatchEmbed(nn.Module):
    """Image to Patch Embedding"""

    def __init__(
        self,
        patch_size: int = 7,
        patch_stride: int = 4,
        in_chans: int = 3,
        patch_embed_dim: int = 768,
        flatten: bool = True,
    ):
        super().__init__()
        self.patch_size = (patch_size, patch_size, patch_size)
        self.proj = nn.Conv3d(
            in_chans,
            patch_embed_dim,
            kernel_size=self.patch_size,
            stride=patch_stride,
            padding=(
                self.patch_size[0] // 2,
                self.patch_size[1] // 2,
                self.patch_size[2] // 2,
            ),
        )
        # self.norm = nn.LayerNorm(embed_dim)
        self.flatten = flatten
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        _, _, H, W, D = x.shape
        if self.flatten:
            # BCHW -> BNC
            x = x.flatten(2).transpose(1, 2)
        # x = self.norm(x)
        x = self.act(x)
        return x, H, W, D


# From "Conditional Positional Encodings for Vision Transformers" by Chu et al., 2021
# https://github.com/Meituan-AutoML/Twins/blob/fa2f80e62794eaa55e2c1fbb41679a718ff642d9/segmentation/gvt.py
class PosCNN(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int = 768, s: int = 1, k: int = 3):
        super().__init__()
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=k,
            stride=s,
            padding=k // 2,
            bias=False,
            groups=embed_dim,
        )
        self.s = s

    def forward(self, x: torch.Tensor, H: int, W: int, D: int) -> torch.Tensor:
        B, N, C = x.shape
        feat_token = x
        cnn_feat = feat_token.transpose(1, 2).reshape(B, C, H, W, D)
        if self.s == 1:
            x = self.proj(cnn_feat) + cnn_feat
        else:
            x = self.proj(cnn_feat)
        x = x.flatten(2).transpose(1, 2)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: float = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        sr_ratio: float = 1,
        linear: bool = False,
    ):
        super().__init__()
        assert dim % num_heads == 0, (
            f"dim {dim} should be divided by num_heads {num_heads}."
        )

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.linear = linear
        self.sr_ratio = sr_ratio
        if not linear:
            if sr_ratio > 1:
                self.sr = nn.Conv3d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
                self.norm = nn.LayerNorm(dim)
        else:
            self.pool = nn.AdaptiveAvgPool3d(7)
            self.sr = nn.Conv3d(dim, dim, kernel_size=1, stride=1)
            self.norm = nn.LayerNorm(dim)
            self.act = nn.GELU()

    def forward(self, x: torch.Tensor, H: int, W: int, D: int) -> torch.Tensor:
        B, N, C = x.shape
        # q = (
        #     self.q(x)
        #     .reshape(B, N, self.num_heads, C // self.num_heads)
        #     .permute(0, 2, 1, 3)
        # )
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads)
        q = q.permute(0, 2, 1, 3)  # B, nheads, N, C // nheads

        if not self.linear:
            if self.sr_ratio > 1:
                # x_ = x.permute(0, 2, 1).reshape(B, C, H, W, D)
                x_ = x.permute(0, 2, 1).reshape(B, C, H, W, D)
                # x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
                x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
                x_ = self.norm(x_)
            else:
                x_ = x
        else:
            # x_ = x.permute(0, 2, 1).reshape(B, C, H, W, D)
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W, D)
            # x_ = self.sr(self.pool(x_)).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.sr(self.pool(x_)).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            x_ = self.act(x_)

        # kv = (
        #     self.kv(x_)
        #     .reshape(B, -1, 2, self.num_heads, C // self.num_heads)
        #     .permute(2, 0, 3, 1, 4)
        # )
        kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads)
        kv = kv.permute(2, 0, 3, 1, 4)  # 2, B, nheads, N, C // nheads
        k, v = kv[0], kv[1]

        # attn = (q @ k.transpose(-2, -1)) * self.scale  # B, nheads, N, N
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # B, nheads, N, N
        # attn = attn.softmax(dim=-1) # B, nheads, N, N
        attn = torch.softmax(attn, dim=-1)  # B, nheads, N, N
        attn = self.attn_drop(attn)

        # x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x
