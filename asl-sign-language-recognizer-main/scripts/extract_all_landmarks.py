#!/usr/bin/env python3
"""High-throughput batch landmark extractor using persistent worker MediaPipe sessions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from ml.landmarks import extract_video_landmarks


_worker_holistic = None


def init_worker():
    """Initialize a single persistent Holistic graph per worker process with high complexity."""
    global _worker_holistic
    import mediapipe as mp
    _worker_holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        smooth_landmarks=True,
    )


def process_sample(sample_data, output_dir_str, target_frames=45):
    global _worker_holistic
    video_id, path_str = sample_data
    out_path = Path(output_dir_str) / f"{video_id}.npy"
    if out_path.exists():
        return video_id, True, "cached"



# [Milestone 1/3: architecture refinement]
