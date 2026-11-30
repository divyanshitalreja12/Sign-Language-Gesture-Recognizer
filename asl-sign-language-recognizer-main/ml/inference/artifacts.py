"""Load and validate an exported recognition artifact."""

from pathlib import Path

import numpy as np
import torch

from ..io import read_json, sha256
from ..model import CNNLSTM, choose_device
from ..video import PREPROCESS


def load_checkpoint(checkpoint, device="auto"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("schema_version") != 1 or saved.get("preprocessing") != PREPROCESS:
        raise ValueError("Unsupported checkpoint/preprocessing version")
    if len(set(saved["labels"])) != len(saved["labels"]):
        raise ValueError("Invalid vocabulary")
    selected, note = choose_device(device)
    model = CNNLSTM(len(saved["labels"]), pretrained=False).to(selected)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval(), saved, selected, note


def load_artifact(artifact, device="auto"):
    root = Path(artifact)
    meta = read_json(root / "artifact.json")
    if meta.get("schema_version") != 1 or set(meta["checksums"]) != {
        "model.pt",
        "labels.json",
        "calibration.json",
    }:
        raise ValueError("Artifact checksum manifest is incomplete or incompatible")
    for name, digest in meta["checksums"].items():
        if (
            name not in {"model.pt", "labels.json", "calibration.json"}
            or sha256(root / name) != digest
        ):
            raise ValueError("Artifact checksum/name mismatch")
    model, saved, selected, note = load_checkpoint(root / "model.pt", device)
    labels, cal = read_json(root / "labels.json"), read_json(root / "calibration.json")
    if labels != saved["labels"] or cal["checkpoint_sha256"] != meta["source_checkpoint_sha256"]:
        raise ValueError("Artifact vocabulary/calibration mismatch")
    if cal["dataset_fingerprint"] != saved["dataset_fingerprint"]:
        raise ValueError("Artifact calibration dataset mismatch")
    if (
        not np.isfinite(cal["temperature"])
        or cal["temperature"] <= 0
        or not np.isfinite(cal["threshold"])
        or not 0 <= cal["threshold"] <= 1
    ):
        raise ValueError("Invalid artifact calibration values")
    return model, saved, selected, note, meta, cal
