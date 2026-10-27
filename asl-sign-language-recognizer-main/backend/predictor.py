"""Lazy, checksum-validated inference service with artifact hot-reload."""
from pathlib import Path
from threading import Lock
import time

import numpy as np
import torch

from ml.evaluate import load_artifact
from ml.io import read_json
from ml.metrics import probabilities
from ml.video import read_clip
from ml.landmark_predict import LandmarkPredictor


class ModelArtifactError(RuntimeError):
    """The exported model cannot be loaded safely."""


class Predictor:
    def __init__(self, artifact: Path, fallback_artifact: Path | None = None):
        self.artifact = artifact
        self.fallback_artifact = fallback_artifact


# [Milestone 4/35: architecture refinement]
