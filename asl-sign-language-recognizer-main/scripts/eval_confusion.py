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


# [Milestone 1/5: architecture refinement]
