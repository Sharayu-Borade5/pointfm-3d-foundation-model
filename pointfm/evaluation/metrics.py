"""
Evaluation metrics for 3D point cloud tasks.

Implements:
  - Semantic segmentation: mIoU, per-class IoU, overall accuracy
  - Instance segmentation: PQ (panoptic quality)
  - Scene retrieval: Recall@K, MRR
  - Detection: mAP with 3D BEV IoU thresholds
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class SegmentationMetrics:
    """Online confusion-matrix accumulator for semantic segmentation."""

    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes  = num_classes
        self.ignore_index = ignore_index
        self.conf_matrix  = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray):
        """Update with flat integer arrays (N,)."""
        valid = gt != self.ignore_index
        pred, gt = pred[valid], gt[valid]
        pred = pred.clip(0, self.num_classes - 1)
        idx = self.num_classes * gt.astype(np.int64) + pred.astype(np.int64)
        np.add.at(self.conf_matrix.ravel(), idx, 1)

    def miou(self) -> float:
        tp = np.diag(self.conf_matrix)
        fn = self.conf_matrix.sum(1) - tp
        fp = self.conf_matrix.sum(0) - tp
        denom = tp + fn + fp
        iou = np.where(denom > 0, tp / denom, np.nan)
        return float(np.nanmean(iou))

    def per_class_iou(self) -> np.ndarray:
        tp = np.diag(self.conf_matrix)
        fn = self.conf_matrix.sum(1) - tp
        fp = self.conf_matrix.sum(0) - tp
        denom = tp + fn + fp
        return np.where(denom > 0, tp / denom, np.nan)

    def overall_accuracy(self) -> float:
        total = self.conf_matrix.sum()
        return float(np.diag(self.conf_matrix).sum() / total) if total > 0 else 0.0

    def reset(self):
        self.conf_matrix[:] = 0


class RetrievalMetrics:
    """Recall@K and MRR for scene retrieval."""

    @staticmethod
    def recall_at_k(
        query_descriptors: np.ndarray,
        db_descriptors:    np.ndarray,
        query_labels:      np.ndarray,
        db_labels:         np.ndarray,
        k_values:          list[int] = (1, 5, 10),
    ) -> dict[str, float]:
        # Cosine similarity
        q = query_descriptors / (np.linalg.norm(query_descriptors, axis=1, keepdims=True) + 1e-8)
        d = db_descriptors   / (np.linalg.norm(db_descriptors,    axis=1, keepdims=True) + 1e-8)
        sim = q @ d.T  # (Q, DB)

        results = {}
        for k in k_values:
            top_k_idx = np.argsort(-sim, axis=1)[:, :k]
            correct = 0
            for i, row in enumerate(top_k_idx):
                if np.any(db_labels[row] == query_labels[i]):
                    correct += 1
            results[f"Recall@{k}"] = correct / len(query_labels)

        # MRR
        ranks = np.argsort(-sim, axis=1)
        mrr = 0.0
        for i, row in enumerate(ranks):
            for rank, idx in enumerate(row):
                if db_labels[idx] == query_labels[i]:
                    mrr += 1.0 / (rank + 1)
                    break
        results["MRR"] = mrr / len(query_labels)
        return results
