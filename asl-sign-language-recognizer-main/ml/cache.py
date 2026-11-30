"""Disposable feature cache with provenance keys and a hard byte budget."""

import os
from pathlib import Path

import numpy as np

from .io import fingerprint, require_space


class FeatureCache:
    def __init__(self, root=".cache/features", budget=1024**3):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.budget = budget

    @staticmethod
    def key(backbone, dataset, preprocessing, video, frames, augmentation_seed):
        return fingerprint(
            {
                "backbone": backbone,
                "dataset": dataset,
                "preprocessing": preprocessing,
                "video": video,
                "frames": frames,
                "augmentation_seed": augmentation_seed,
            }
        )

    def get(self, key):
        path = self.root / (key + ".npy")
        if not path.exists():
            return None
        value = np.load(path, allow_pickle=False)
        os.utime(path, None)
        return value

    def put(self, key, value):
        needed = value.nbytes + 256
        if needed > self.budget:
            raise ValueError("Feature entry exceeds entire cache budget")
        files = sorted(self.root.glob("*.npy"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        for file in files:
            if total + needed <= self.budget:
                break
            total -= file.stat().st_size
            file.unlink()
        require_space(self.root, needed)
        temp = self.root / (key + ".partial")
        with temp.open("wb") as f:
            np.save(f, value, allow_pickle=False)
        temp.replace(self.root / (key + ".npy"))
