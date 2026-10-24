"""Training pipeline for LandmarkClassifier on MediaPipe spatial-temporal sequences."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from ml.landmark_model import LandmarkClassifier
from ml.landmarks import FEATURE_DIM, ENHANCED_FEATURE_DIM, compute_enhanced_features


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    """Focal Loss with label smoothing to penalize hard signs and avoid overconfidence."""
    def __init__(self, gamma=2.2, label_smoothing=0.08):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce_loss = torch.nn.functional.cross_entropy(inputs, targets, reduction='none', label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class LandmarkDataset(Dataset):
    def __init__(self, samples, landmark_dir="data/landmarks", augment=False):
        self.samples = samples
        self.landmark_dir = Path(landmark_dir)
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def _augment(self, coords):
        T = coords.shape[0]
        pts = coords.reshape(T, -1, 3).copy()
        mask = np.any(pts != 0, axis=-1, keepdims=True)

        # 1. Scale jitter: ±8%
        scale = np.random.uniform(0.92, 1.08)
        pts = np.where(mask, pts * scale, 0.0)

        # 2. Planar rotation: ±8 degrees in (x, y)
        theta = np.radians(np.random.uniform(-8.0, 8.0))
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rot_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)

        for t in range(T):
            xy = pts[t, :, :2]
            valid = np.any(xy != 0, axis=-1)
            pts[t, valid, :2] = np.dot(xy[valid], rot_mat)

        # 3. Spatial translation jitter (±0.02 in x, y)
        shift_xy = np.random.uniform(-0.02, 0.02, size=(1, 1, 2)).astype(np.float32)
        pts[:, :, :2] = np.where(mask[:, :, :2], pts[:, :, :2] + shift_xy, 0.0)

        # 4. Subtle coordinate Gaussian noise on active points
        noise = np.random.normal(0, 0.005, pts.shape).astype(np.float32)
        pts = np.where(mask, pts + noise, 0.0)

        # 5. Temporal Frame Cutout (dropout 1-3 consecutive frames with 50% prob)
        if np.random.random() < 0.5:
            drop_len = np.random.randint(1, 4)
            start_t = np.random.randint(0, max(1, T - drop_len))
            pts[start_t:start_t + drop_len] = 0.0

        # 6. Hand Occlusion / tracking dropout (with 25% prob, briefly zero out one hand)
        if np.random.random() < 0.25:
            hand_idx = 0 if np.random.random() < 0.5 else 21  # Left hand: 0-21, Right hand: 21-42
            occ_len = np.random.randint(2, 6)
            start_occ = np.random.randint(0, max(1, T - occ_len))


# [Milestone 5/20: architecture refinement]
