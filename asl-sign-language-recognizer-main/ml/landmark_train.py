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



# [Milestone 1/20: architecture refinement]
