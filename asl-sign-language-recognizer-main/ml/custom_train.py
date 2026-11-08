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


# [Milestone 2/35: architecture refinement]
