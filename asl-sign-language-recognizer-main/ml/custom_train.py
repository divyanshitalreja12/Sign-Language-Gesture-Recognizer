"""Custom Sign few-shot fine-tuning pipeline.

Adapts the MediaPipe Spatial-Temporal Landmark model to recognize user-defined custom signs
alongside the official WLASL-100 vocabulary.
"""
from collections import Counter
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml.landmark_model import LandmarkClassifier
from ml.landmarks import (
    ENHANCED_FEATURE_DIM,
    FEATURE_DIM,
    compute_enhanced_features,
    extract_video_landmarks,
    temporal_resample,
)
from ml.landmark_train import FocalLoss, LandmarkDataset, seed_everything, train_epoch, evaluate


CUSTOM_DATA_DIR = Path("data/custom_signs")
CUSTOM_CHECKPOINT = Path("artifacts/landmarks/custom_model.pt")
CUSTOM_MANIFEST = Path("artifacts/landmarks/custom_manifest.json")
BASE_CHECKPOINT = Path("artifacts/landmarks/best_landmark_model.pt")
LABELS_PATH = Path("data/wlasl100/metadata/label_map.json")


def scan_custom_dataset(data_dir=CUSTOM_DATA_DIR, extract_missing=False):
    """Scan custom sign directory structure: data/custom_signs/<sign_name>/<clip_id>.mp4/.npy."""
    data_dir = Path(data_dir)
    signs = {}
    if not data_dir.exists():
        return signs

    for sign_dir in sorted(data_dir.iterdir()):


# [Milestone 4/35: architecture refinement]
