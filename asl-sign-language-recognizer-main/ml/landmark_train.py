"""Stable entry point for landmark model training."""

from ml.offline.landmark_training import (
    FocalLoss,
    LandmarkDataset,
    evaluate,
    seed_everything,
    train_epoch,
    train_landmark_model,
)

__all__ = [
    "FocalLoss",
    "LandmarkDataset",
    "evaluate",
    "seed_everything",
    "train_epoch",
    "train_landmark_model",
]

if __name__ == "__main__":
    train_landmark_model()
