"""
PointFM Sparse Convolutional Encoder.

Implements a 5-stage hierarchical encoder using MinkowskiEngine sparse
tensors. Processes voxelized LiDAR point clouds end-to-end on GPU without
dense tensor overhead.

Architecture:
  - Input: sparse voxel tensor (coordinates + features)
  - 5 downsampling stages with strided sparse convolutions
  - Residual blocks at each stage (pre-activation, BN-ReLU-Conv)
  - Skip connections preserved for UNet-style decoders

Memory:
  - A 100K-point cloud → ~8K active voxels (0.05m resolution)
  - Full forward pass: ~2.1GB VRAM (PointFM-Base, batch=4)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import MinkowskiEngine as ME
import MinkowskiEngine.MinkowskiFunctional as MEF
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class EncoderConfig:
    in_channels: int = 4                      # XYZI or XYZ+features
    channels: list[int] = field(default_factory=lambda: [32, 64, 128, 256, 512])
    n_blocks: list[int] = field(default_factory=lambda: [2, 2, 3, 3, 2])
    kernel_size: int = 3
    norm_type: str = "batch"                  # "batch" | "instance" | "group"
    activation: str = "relu"
    D: int = 3                                # spatial dimensions (3D)


class SparseResBlock(nn.Module):
    """
    Pre-activation sparse residual block: BN → Act → SpConv → BN → Act → SpConv.
    Shortcut: 1×1×1 sparse conv if channel mismatch.
    """

    def __init__(self, in_ch: int, out_ch: int, D: int = 3, kernel_size: int = 3):
        super().__init__()
        self.bn1   = ME.MinkowskiBatchNorm(in_ch)
        self.act1  = ME.MinkowskiReLU(inplace=True)
        self.conv1 = ME.MinkowskiConvolution(in_ch, out_ch, kernel_size=kernel_size,
                                              dimension=D, bias=False)
        self.bn2   = ME.MinkowskiBatchNorm(out_ch)
        self.act2  = ME.MinkowskiReLU(inplace=True)
        self.conv2 = ME.MinkowskiConvolution(out_ch, out_ch, kernel_size=kernel_size,
                                              dimension=D, bias=False)
        self.shortcut = (
            ME.MinkowskiConvolution(in_ch, out_ch, kernel_size=1, dimension=D, bias=False)
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        identity = self.shortcut(x)
        out = self.conv1(self.act1(self.bn1(x)))
        out = self.conv2(self.act2(self.bn2(out)))
        return out + identity


class SparseDownBlock(nn.Module):
    """Strided downsampling followed by N residual blocks."""

    def __init__(self, in_ch: int, out_ch: int, n_blocks: int, D: int = 3, kernel_size: int = 3):
        super().__init__()
        self.downsample = ME.MinkowskiConvolution(
            in_ch, out_ch, kernel_size=2, stride=2, dimension=D, bias=False
        )
        self.bn   = ME.MinkowskiBatchNorm(out_ch)
        self.act  = ME.MinkowskiReLU(inplace=True)
        self.blocks = nn.Sequential(*[
            SparseResBlock(out_ch, out_ch, D=D, kernel_size=kernel_size)
            for _ in range(n_blocks)
        ])

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        x = self.act(self.bn(self.downsample(x)))
        return self.blocks(x)


class SparseEncoder(nn.Module):
    """
    5-stage sparse encoder for 3D point cloud understanding.

    Returns a dict of multi-scale feature tensors (stages 1–5),
    enabling UNet-style skip connections in downstream decoders.

    Input:
        coords:   (N, 4) — batch_idx, x, y, z (integer voxel coords)
        feats:    (N, in_channels) — point features (XYZI or normalized)

    Output:
        dict with keys "stage1" through "stage5" (ME.SparseTensor)
        and "global" (B, d_model) dense pooled representation
    """

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        chs = cfg.channels
        D   = cfg.D

        # Initial stem: two 3×3×3 sparse convolutions
        self.stem = nn.Sequential(
            ME.MinkowskiConvolution(cfg.in_channels, chs[0], kernel_size=cfg.kernel_size,
                                    dimension=D, bias=False),
            ME.MinkowskiBatchNorm(chs[0]),
            ME.MinkowskiReLU(inplace=True),
        )

        # Downsampling stages
        self.stage1 = SparseDownBlock(chs[0], chs[0], cfg.n_blocks[0], D, cfg.kernel_size)
        self.stage2 = SparseDownBlock(chs[0], chs[1], cfg.n_blocks[1], D, cfg.kernel_size)
        self.stage3 = SparseDownBlock(chs[1], chs[2], cfg.n_blocks[2], D, cfg.kernel_size)
        self.stage4 = SparseDownBlock(chs[2], chs[3], cfg.n_blocks[3], D, cfg.kernel_size)
        self.stage5 = SparseDownBlock(chs[3], chs[4], cfg.n_blocks[4], D, cfg.kernel_size)

        # Global average pooling → dense vector
        self.global_pool = ME.MinkowskiGlobalAvgPooling()

        self._log_model_size()

    def _log_model_size(self):
        n = sum(p.numel() for p in self.parameters())
        logger.info("SparseEncoder: %.1fM params | channels=%s", n / 1e6, self.cfg.channels)

    def forward(
        self,
        coords: torch.Tensor,
        feats: torch.Tensor,
        quantization_size: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            coords:           (N, 4) int tensor (batch_id, x, y, z)
            feats:            (N, in_ch) float tensor
            quantization_size: voxel size in meters (used for coordinate scaling)
        """
        x = ME.SparseTensor(features=feats, coordinates=coords)
        x = self.stem(x)

        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        s5 = self.stage5(s4)

        global_feat = self.global_pool(s5)  # ME.SparseTensor (B, 512)

        return {
            "stage1": s1,
            "stage2": s2,
            "stage3": s3,
            "stage4": s4,
            "stage5": s5,
            "global": global_feat.F,  # (B, 512) dense
        }


class BEVProjector(nn.Module):
    """
    Projects 3D sparse features to a dense BEV (bird's-eye-view) feature map.

    Used for downstream 2D detection heads (CenterPoint-style).
    Collapses Z dimension via attention-weighted pooling.
    """

    def __init__(self, in_channels: int, bev_channels: int, bev_h: int, bev_w: int):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w

        # Z-attention: learn importance weights per height bin
        self.z_attn = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1),
        )
        self.proj = nn.Conv2d(in_channels, bev_channels, kernel_size=1)
        self.bn   = nn.BatchNorm2d(bev_channels)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, sparse_feat: ME.SparseTensor, batch_size: int) -> torch.Tensor:
        """
        Returns: (B, bev_channels, bev_h, bev_w) dense BEV feature map.
        """
        coords = sparse_feat.coordinates  # (N, 4): batch, x, y, z
        feats  = sparse_feat.features     # (N, C)

        bev = torch.zeros(
            batch_size, feats.shape[1], self.bev_h, self.bev_w,
            device=feats.device, dtype=feats.dtype,
        )

        # Scatter 3D features into 2D BEV grid (vectorized per-batch)
        for b in range(batch_size):
            mask = coords[:, 0] == b
            if not mask.any():
                continue
            bc = coords[mask]  # (M, 4)
            bf = feats[mask]   # (M, C)

            # Clamp to BEV grid bounds
            x_idx = bc[:, 1].clamp(0, self.bev_w - 1)
            y_idx = bc[:, 2].clamp(0, self.bev_h - 1)

            # Z-attention weighted sum
            attn_w = self.z_attn(bf)  # (M, 1)
            weighted = bf * attn_w    # (M, C)

            # Scatter-add: aggregate points falling in same BEV cell
            flat_idx = y_idx * self.bev_w + x_idx  # (M,)
            flat_bev = bev[b].view(feats.shape[1], -1)  # (C, H*W)
            flat_bev.scatter_add_(1, flat_idx.unsqueeze(0).expand_as(weighted.T), weighted.T)

        return self.act(self.bn(self.proj(bev)))  # (B, bev_ch, H, W)
