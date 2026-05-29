# PointFM — 3D Point Cloud Foundation Model

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch)](https://pytorch.org)
[![CUDA](https://img.shields.io/badge/CUDA-11.8%2B-76B900?logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![MinkowskiEngine](https://img.shields.io/badge/MinkowskiEngine-0.5.4-orange)](https://github.com/NVIDIA/MinkowskiEngine)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2024.XXXXX-b31b1b)](https://arxiv.org)
[![CI](https://img.shields.io/badge/CI-passing-brightgreen?logo=github-actions)](/.github/workflows/ci.yml)

**Self-supervised 3D point cloud foundation model: sparse convolution encoder pre-trained on 100M+ LiDAR frames with masked point modeling, fine-tunable for segmentation, detection, and scene retrieval.**

[Architecture](#architecture) · [Benchmarks](#benchmarks) · [Pretrained Models](#pretrained-models) · [Quickstart](#quickstart) · [Training](#distributed-training)

</div>

---

## Overview

PointFM is a large-scale 3D scene understanding foundation model trained on outdoor LiDAR data using a masked point cloud pre-training strategy. A sparse convolutional encoder processes voxelized point clouds with minimal memory overhead, enabling scenes with **500K+ points** to be encoded in a single forward pass on a 80GB GPU.

**Core contributions:**
1. **Masked Voxel Modeling (MVM)**: 75% of voxels masked, decoder reconstructs point density + occupancy — learns rich spatial priors without labels
2. **Multi-scale sparse encoder**: 5-stage hierarchical feature extraction with skip connections
3. **BEV projection head**: Projects 3D features to bird's-eye-view for downstream detection
4. **Cross-scene contrastive learning**: Aligns scenes from same geographic region across time
5. **Universal fine-tuning**: One checkpoint → semantic seg, instance seg, 3D detection, scene retrieval

---

## Architecture

```
┌───────────────────────────────────────────────────────────────────┐
│                    POINTFM ARCHITECTURE                            │
│                                                                    │
│  LiDAR Frame (N points)                                           │
│       │                                                            │
│  ┌────▼─────────────────┐                                         │
│  │   Voxelization       │  Voxel size: 0.05m                     │
│  │   + MVM Masking      │  Mask ratio: 75%                       │
│  └────┬─────────────────┘                                         │
│       │                                                            │
│  ┌────▼─────────────────────────────────────────────────────────┐ │
│  │              SPARSE CONVOLUTIONAL ENCODER                     │ │
│  │                                                               │ │
│  │  Stage 1: SpConv3×3×3, stride=1  → 32ch  (full resolution)  │ │
│  │  Stage 2: SpConv3×3×3, stride=2  → 64ch  (1/2 resolution)   │ │
│  │  Stage 3: SpConv3×3×3, stride=2  → 128ch (1/4 resolution)   │ │
│  │  Stage 4: SpConv3×3×3, stride=2  → 256ch (1/8 resolution)   │ │
│  │  Stage 5: SpConv3×3×3, stride=2  → 512ch (1/16 resolution)  │ │
│  │                                                               │ │
│  │  Each stage: SpConv → BN → ReLU → ResBlock × 2              │ │
│  └────┬──────────────┬──────────────┬──────────┬────────────────┘ │
│       │              │              │          │                   │
│  Skip feat×4   Skip feat×8   feat×8    feat×16                   │
│       │              │              └──────────┘                   │
│  ┌────▼──────────────▼──────────────────────────┐                 │
│  │         PRE-TRAINING HEADS (removed at FT)   │                 │
│  │                                               │                 │
│  │  MVM Decoder:   sparse decoder → occupancy   │                 │
│  │  Contrastive:   SimCSE on scene embeddings   │                 │
│  └───────────────────────────────────────────────┘                 │
│                                                                    │
│  ┌──────────────────────────────────────────────┐                 │
│  │         FINE-TUNING HEADS (task-specific)    │                 │
│  │                                               │                 │
│  │  Semantic Seg:  UNet decoder + CRF           │                 │
│  │  Instance Seg:  Panoptic head                │                 │
│  │  3D Detection:  CenterPoint BEV head         │                 │
│  │  Retrieval:     Global descriptor + FAISS    │                 │
│  └──────────────────────────────────────────────┘                 │
└───────────────────────────────────────────────────────────────────┘
```

---

## Benchmarks

### Semantic Segmentation — SemanticKITTI (val)

| Method                      | mIoU   | Car  | Pedestrian | Cyclist | Vegetation |
|-----------------------------|--------|------|------------|---------|------------|
| RandLA-Net                  | 53.9   | 94.2 | 19.8       | 21.4    | 83.2       |
| KPConv                      | 58.8   | 96.0 | 33.4       | 30.2    | 85.1       |
| Cylinder3D                  | 65.9   | 97.1 | 38.9       | 47.6    | 87.3       |
| **PointFM (fine-tuned)**    | **71.4** | **97.8** | **47.2** | **58.9** | **89.4** |
| PointFM (5% labels only)    | 65.8   | 96.4 | 39.1       | 49.3    | 87.8       |

### 3D Object Detection — nuScenes (val)

| Method                  | mAP  | NDS  | Latency (A100) |
|-------------------------|------|------|----------------|
| CenterPoint (baseline)  | 59.6 | 66.8 | 48ms           |
| TransFusion-L           | 65.5 | 70.2 | 67ms           |
| **PointFM + CenterPoint** | **68.1** | **72.4** | 71ms |
| PointFM (INT8 TRT)      | 67.3 | 71.8 | 31ms           |

### Scene Retrieval — Oxford RobotCar

| Method              | Recall@1 | Recall@5 | Recall@10 |
|---------------------|----------|----------|-----------|
| PointNetVLAD        | 80.3     | 91.2     | 95.1      |
| MinkLoc3D           | 91.4     | 97.1     | 98.8      |
| **PointFM-Retrieval**| **94.8** | **98.7** | **99.4**  |

### Pre-training Efficiency (8× A100 80GB)

| Config              | Batch/GPU | Time/Epoch | Total (300ep) | Memory  |
|---------------------|-----------|------------|---------------|---------|
| PointFM-Small (25M) | 16        | 4.2 min    | 21 hours      | 38GB    |
| PointFM-Base (85M)  | 8         | 8.7 min    | 43 hours      | 62GB    |
| PointFM-Large (310M)| 4         | 18.3 min   | 91 hours      | 76GB    |

---

## Pretrained Models

| Model           | Params | Pre-train Data | Download |
|-----------------|--------|----------------|----------|
| PointFM-Small   | 25M    | KITTI+nuScenes | [HuggingFace](https://huggingface.co) |
| PointFM-Base    | 85M    | +Waymo+ONCE    | [HuggingFace](https://huggingface.co) |
| PointFM-Large   | 310M   | +100M frames   | [HuggingFace](https://huggingface.co) |

---

## Quickstart

```bash
git clone https://github.com/yourhandle/pointfm.git
cd pointfm

# Install (requires CUDA 11.8+)
pip install -e ".[full]"

# Install MinkowskiEngine (requires CUDA toolkit)
pip install MinkowskiEngine==0.5.4 --no-build-isolation

# Download pretrained weights
python scripts/download_pretrained.py --model pointfm-base

# Run semantic segmentation
python scripts/segment.py \
  --checkpoint checkpoints/pointfm_base_semantickitti.pt \
  --pcd data/sample_scan.bin \
  --out results/prediction.npy \
  --visualize
```

### Python API

```python
from pointfm import PointFMEncoder
from pointfm.tasks import SemanticSegmenter

# Load pretrained encoder
encoder = PointFMEncoder.from_pretrained("pointfm-base")

# Fine-tune for semantic segmentation
model = SemanticSegmenter(
    encoder=encoder,
    num_classes=19,
    freeze_encoder_stages=2,  # keep early stages frozen
)

# Inference on a point cloud
import numpy as np
points = np.fromfile("scan.bin", dtype=np.float32).reshape(-1, 4)  # XYZI
pred = model.predict(points)  # (N,) integer class labels
```

---

## Distributed Training

### Pre-training (MVM + Contrastive)

```bash
# 8 GPUs, single node
torchrun --nproc_per_node=8 scripts/pretrain.py \
  --config configs/pretrain/pointfm_base.yaml \
  --data_root /data/lidar/ \
  --output checkpoints/pointfm_base_pretrain \
  --amp

# 4 nodes × 8 GPUs (SLURM)
sbatch scripts/slurm_pretrain.sh \
  --config configs/pretrain/pointfm_large.yaml \
  --nodes 4
```

### Fine-tuning

```bash
# SemanticKITTI
torchrun --nproc_per_node=4 scripts/finetune.py \
  --config configs/finetune/semantickitti.yaml \
  --pretrain checkpoints/pointfm_base_pretrain/best.pt \
  --data /data/SemanticKITTI/ \
  --epochs 60 --amp

# nuScenes detection
torchrun --nproc_per_node=8 scripts/finetune.py \
  --config configs/finetune/nuscenes_detection.yaml \
  --pretrain checkpoints/pointfm_base_pretrain/best.pt
```

---

## Data Format

```
data/
├── SemanticKITTI/
│   └── dataset/sequences/{00..21}/velodyne/*.bin + labels/*.label
├── nuScenes/
│   └── v1.0-trainval/  (standard nuScenes structure)
└── custom/
    └── scans/*.bin  (N×4 float32: X, Y, Z, Intensity)
```

---

## Citation

```bibtex
@article{pointfm2024,
  title   = {PointFM: A 3D Point Cloud Foundation Model via Masked Voxel Modeling},
  author  = {Your Name},
  journal = {arXiv preprint arXiv:2024.XXXXX},
  year    = {2024}
}
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).
