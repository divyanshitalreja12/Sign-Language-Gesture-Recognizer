"""Kinematic diagnostic evaluator for interactive ASL learning.

Evaluates user sign attempts against target glosses and generates actionable,
kinematic-based feedback on hand count, spatial elevation, movement dynamics,
and common confusion patterns.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ml.curriculum import SIGN_HINTS, get_curriculum, resolve_reference_video


# [Milestone 3/40: architecture refinement]
