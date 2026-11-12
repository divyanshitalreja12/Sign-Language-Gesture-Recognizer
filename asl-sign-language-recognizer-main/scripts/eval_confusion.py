#!/usr/bin/env python3
"""Per-class accuracy and confusion matrix reporter.

Usage:
    .venv/bin/python scripts/eval_confusion.py \
        --checkpoint artifacts/experiments/finetune-16-seed17/best.pt \
        --manifest   reports/dataset/manifest.json \
        --output     reports/confusion

Outputs:
    reports/confusion/per_class.json  – per-class precision / recall / f1
    reports/confusion/top_errors.txt  – 10 worst-performing glosses
    reports/confusion/matrix.csv      – full NxN confusion matrix (TSV)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ml.io import load_manifest
from ml.model import CNNLSTM, choose_device
from ml.train import ClipInputs, evaluate_rows, usable_rows
from ml.video import PREPROCESS


def main():
    parser = argparse.ArgumentParser(description="Per-class confusion matrix reporter")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt checkpoint")
    parser.add_argument("--manifest", default="reports/dataset/manifest.json")
    parser.add_argument("--output", default="reports/confusion")
    parser.add_argument("--split", default="val", choices=["val", "test"],
                        help="Which split to evaluate on (default: val)")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {checkpoint_path}", flush=True)
    saved = torch.load(checkpoint_path, map_location="cpu")
    labels = saved["labels"]
    num_classes = len(labels)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    if "model_state" in saved:
        # Landmark model
        from ml.landmark_model import LandmarkClassifier
        from ml.landmark_train import LandmarkDataset
        from torch.utils.data import DataLoader

        print(f"Detected Landmark Spatial-Temporal Model. Using device: {device}", flush=True)
        in_features = saved.get("in_features", 705)
        model = LandmarkClassifier(in_features=in_features, num_classes=num_classes).to(device)
        model.load_state_dict(saved["model_state"])
        model.eval()

        manifest = load_manifest(args.manifest)
        cached_ids = {p.stem for p in Path("data/landmarks").glob("*.npy")}
        rows = [s for s in manifest["samples"] if s["split"] == args.split and s["video_id"] in cached_ids]
        if not rows:
            raise ValueError(f"No usable landmark samples in split '{args.split}'")

        print(f"Evaluating {len(rows)} clips from the '{args.split}' split …", flush=True)
        ds = LandmarkDataset(rows, landmark_dir="data/landmarks", augment=False)
        loader = DataLoader(ds, batch_size=32, shuffle=False)



# [Milestone 2/5: architecture refinement]
