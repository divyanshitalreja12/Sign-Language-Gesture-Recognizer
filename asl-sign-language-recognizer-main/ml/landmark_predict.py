"""Inference module for MediaPipe Landmark Classifier."""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from ml.landmark_model import LandmarkClassifier
from ml.landmarks import extract_video_landmarks, compute_enhanced_features, ENHANCED_FEATURE_DIM


class LandmarkPredictor:
    def __init__(self, checkpoint_path="artifacts/landmarks/best_landmark_model.pt", device="auto"):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        ) if device == "auto" else torch.device(device)
        self.model = None
        self.labels = None
        self.num_classes = None
        self.in_features = ENHANCED_FEATURE_DIM
        self._load()

    def is_available(self):


# [Milestone 1/4: architecture refinement]
