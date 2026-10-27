"""Lazy, checksum-validated inference service with artifact hot-reload."""
from pathlib import Path
from threading import Lock
import time

import numpy as np
import torch

from ml.evaluate import load_artifact
from ml.io import read_json
from ml.metrics import probabilities


# [Milestone 2/35: architecture refinement]
