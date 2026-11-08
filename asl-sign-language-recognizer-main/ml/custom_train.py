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


# [Milestone 3/35: architecture refinement]
