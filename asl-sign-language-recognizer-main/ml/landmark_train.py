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


# [Milestone 2/20: architecture refinement]
