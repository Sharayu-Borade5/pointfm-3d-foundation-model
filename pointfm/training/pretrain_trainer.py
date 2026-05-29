"""
Pre-training trainer for PointFM — Masked Voxel Modeling + Contrastive.

Two self-supervised objectives trained jointly:
  1. MVM (Masked Voxel Modeling):
       - Mask 75% of voxels (random + block masking strategy)
       - Decoder predicts occupancy (binary) of masked voxels
       - Loss: focal BCE on masked positions only

  2. Cross-scene Contrastive:
       - Two views from same scene (random crop + flip + intensity jitter)
       - NT-Xent loss on global scene descriptors
       - Positive: same scene, different augmentation
       - Negative: all other scenes in batch

Distributed training: PyTorch DDP, NCCL backend.
AMP: GradScaler + autocast for ~40% speedup on A100.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class FocalBCELoss(nn.Module):
    """Focal BCE for imbalanced occupancy prediction (95% empty voxels)."""

    def __init__(self, gamma: float = 2.0, alpha: float = 0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.where(targets == 1, probs, 1 - probs)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        focal = alpha_t * (1 - pt) ** self.gamma * ce
        return focal.mean()


class NTXentLoss(nn.Module):
    """Normalized temperature-scaled cross-entropy for contrastive learning."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        B = z1.size(0)
        z = torch.cat([z1, z2], dim=0)          # (2B, D)
        z = F.normalize(z, dim=-1)

        sim = torch.matmul(z, z.T) / self.temperature  # (2B, 2B)

        # Mask out self-similarity
        mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, float("-inf"))

        # Positive pairs: (i, i+B) and (i+B, i)
        labels = torch.arange(B, device=z.device)
        labels = torch.cat([labels + B, labels])    # (2B,)

        loss = F.cross_entropy(sim, labels)
        return loss


class VoxelMaskingStrategy:
    """
    Generates masks for MVM. Combines random + block masking.

    Block masking: mask contiguous 3D cuboids (more challenging,
    forces the model to use global context rather than local interpolation).
    """

    def __init__(self, mask_ratio: float = 0.75, block_size: int = 3, block_ratio: float = 0.5):
        self.mask_ratio   = mask_ratio
        self.block_size   = block_size
        self.block_ratio  = block_ratio

    def __call__(self, n_voxels: int, device: torch.device) -> torch.Tensor:
        """Returns boolean mask of shape (n_voxels,) — True = masked."""
        n_block  = int(n_voxels * self.mask_ratio * self.block_ratio)
        n_random = int(n_voxels * self.mask_ratio) - n_block

        mask = torch.zeros(n_voxels, dtype=torch.bool, device=device)

        # Random masking
        if n_random > 0:
            perm = torch.randperm(n_voxels, device=device)[:n_random]
            mask[perm] = True

        # Block masking (approximate — select contiguous indices)
        if n_block > 0:
            start = torch.randint(0, max(1, n_voxels - n_block), (1,)).item()
            mask[start:start + n_block] = True

        return mask


class PointFMPretrainer:
    """
    Pre-training orchestrator for PointFM.

    Training loop:
      for each batch of point cloud scenes:
        1. Voxelize + augment (2 views)
        2. Forward pass encoder + decoder
        3. Compute MVM + contrastive losses
        4. Backward + optimizer step
    """

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        cfg: dict,
        rank: int = 0,
        world_size: int = 1,
        output_dir: str = "checkpoints/pretrain",
    ):
        self.rank       = rank
        self.world_size = world_size
        self.is_main    = rank == 0
        self.cfg        = cfg
        self.device     = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

        encoder = encoder.to(self.device)
        decoder = decoder.to(self.device)

        if world_size > 1:
            self.encoder = DDP(encoder, device_ids=[rank])
            self.decoder = DDP(decoder, device_ids=[rank])
        else:
            self.encoder = encoder
            self.decoder = decoder

        self.mvm_loss         = FocalBCELoss(gamma=2.0, alpha=0.75)
        self.contrastive_loss = NTXentLoss(temperature=cfg.get("temperature", 0.07))
        self.masker           = VoxelMaskingStrategy(
            mask_ratio=cfg.get("mask_ratio", 0.75),
            block_size=cfg.get("block_size", 3),
        )

        all_params = list(encoder.parameters()) + list(decoder.parameters())
        self.optimizer = torch.optim.AdamW(
            all_params,
            lr=cfg.get("lr", 3e-4),
            weight_decay=cfg.get("weight_decay", 0.05),
            betas=(0.9, 0.95),
        )

        self.use_amp = cfg.get("amp", True) and self.device.type == "cuda"
        self.scaler  = GradScaler(enabled=self.use_amp)

        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.global_step = 0
        self.best_loss   = float("inf")

    def train(self, train_loader: DataLoader, n_epochs: int):
        total_steps = len(train_loader) * n_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps, eta_min=1e-6
        )

        for epoch in range(n_epochs):
            if self.world_size > 1:
                train_loader.sampler.set_epoch(epoch)

            epoch_loss = self._train_epoch(train_loader, scheduler)

            if self.is_main:
                logger.info("Epoch %d | loss=%.4f | lr=%.2e", epoch, epoch_loss,
                            self.optimizer.param_groups[0]["lr"])
                if epoch_loss < self.best_loss:
                    self.best_loss = epoch_loss
                    self._save("best.pt", epoch)
                if epoch % 10 == 0:
                    self._save(f"epoch_{epoch:04d}.pt", epoch)

    def _train_epoch(self, loader: DataLoader, scheduler) -> float:
        raw_encoder = self.encoder.module if self.world_size > 1 else self.encoder
        raw_decoder = self.decoder.module if self.world_size > 1 else self.decoder

        total_loss = 0.0
        n_batches  = 0

        for batch in loader:
            # batch contains two augmented views of each scene
            coords1, feats1, coords2, feats2, targets = [
                x.to(self.device, non_blocking=True) for x in batch
            ]

            with autocast(enabled=self.use_amp):
                # View 1: masked encoding + reconstruction
                n_voxels = feats1.size(0)
                mask = self.masker(n_voxels, self.device)

                enc_out1 = self.encoder(coords1[~mask], feats1[~mask])
                pred_occ = self.decoder(enc_out1["stage5"])

                mvm = self.mvm_loss(pred_occ, targets[mask].float())

                # Contrastive: both views encoded, global pooled
                enc_out2 = self.encoder(coords2, feats2)
                z1 = F.normalize(enc_out1["global"], dim=-1)
                z2 = F.normalize(enc_out2["global"], dim=-1)
                contrastive = self.contrastive_loss(z1, z2)

                loss = (
                    self.cfg.get("mvm_weight", 1.0) * mvm +
                    self.cfg.get("contrastive_weight", 0.5) * contrastive
                )

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(list(self.encoder.parameters()) + list(self.decoder.parameters()), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            total_loss += float(loss)
            n_batches  += 1
            self.global_step += 1

        return total_loss / max(n_batches, 1)

    def _save(self, filename: str, epoch: int):
        raw_enc = self.encoder.module if self.world_size > 1 else self.encoder
        raw_dec = self.decoder.module if self.world_size > 1 else self.decoder
        torch.save({
            "epoch":      epoch,
            "global_step": self.global_step,
            "encoder":    raw_enc.state_dict(),
            "decoder":    raw_dec.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "best_loss":  self.best_loss,
            "config":     self.cfg,
        }, os.path.join(self.output_dir, filename))
        logger.info("Checkpoint saved: %s", filename)
