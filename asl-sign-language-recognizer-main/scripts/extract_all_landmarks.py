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

    video_path = Path(path_str)
    if not video_path.exists():
        return video_id, False, "file_missing"

    try:
        landmarks = extract_video_landmarks(video_path, holistic=_worker_holistic, target_frames=target_frames)
        temp_path = out_path.with_suffix(".tmp.npy")
        np.save(temp_path, landmarks, allow_pickle=False)
        temp_path.replace(out_path)
        return video_id, True, "extracted"
    except Exception as exc:
        return video_id, False, str(exc)


def main():
    parser = argparse.ArgumentParser(description="Extract landmarks for WLASL-100 dataset")
    parser.add_argument("--manifest", default="reports/dataset/manifest.json", help="Manifest path")
    parser.add_argument("--output", default="data/landmarks", help="Directory for cached landmark .npy files")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker processes")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of clips")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"Error: Manifest not found at {manifest_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open() as f:
        manifest = json.load(f)

    samples = [s for s in manifest["samples"] if s.get("status") == "usable"]
    if args.limit:
        samples = samples[:args.limit]



# [Milestone 2/3: architecture refinement]
