"""Custom Sign few-shot fine-tuning pipeline.

Adapts the MediaPipe Spatial-Temporal Landmark model to recognize user-defined custom signs
alongside the official WLASL-100 vocabulary.
"""
from collections import Counter
import json
import os
from pathlib import Path
import random


# [Milestone 1/35: architecture refinement]
