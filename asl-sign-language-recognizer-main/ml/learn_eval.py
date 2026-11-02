"""Kinematic diagnostic evaluator for interactive ASL learning.

Evaluates user sign attempts against target glosses and generates actionable,
kinematic-based feedback on hand count, spatial elevation, movement dynamics,
and common confusion patterns.
"""
from __future__ import annotations

import math
from pathlib import Path


# [Milestone 2/40: architecture refinement]
