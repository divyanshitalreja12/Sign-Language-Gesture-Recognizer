"""Custom Sign few-shot fine-tuning pipeline.

Adapts the MediaPipe Spatial-Temporal Landmark model to recognize user-defined custom signs
alongside the official WLASL-100 vocabulary.
"""
from collections import Counter
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml.curriculum import CUSTOM_SIGNS_DIR
from ml.landmark_model import LandmarkClassifier
from ml.landmarks import (
    ENHANCED_FEATURE_DIM,
    FEATURE_DIM,
    compute_enhanced_features,
    extract_video_landmarks,
    temporal_resample,
)
from ml.landmark_train import FocalLoss, LandmarkDataset, seed_everything, train_epoch, evaluate


BUNDLED_MODELS = Path("artifacts/landmarks")
CUSTOM_DATA_DIR = CUSTOM_SIGNS_DIR
CUSTOM_MODEL_DIR = CUSTOM_DATA_DIR.parent / "models" if os.getenv("SIGNSCOPE_DATA_DIR") else BUNDLED_MODELS
CUSTOM_CHECKPOINT = CUSTOM_MODEL_DIR / "custom_model.pt"
CUSTOM_MANIFEST = CUSTOM_MODEL_DIR / "custom_manifest.json"
BASE_CHECKPOINT = BUNDLED_MODELS / "best_landmark_model.pt"
LABELS_PATH = Path("data/wlasl100/metadata/label_map.json")


def active_custom_model_file(path: Path) -> Path:
    return path if path.is_file() else BUNDLED_MODELS / path.name


def scan_custom_dataset(data_dir=CUSTOM_DATA_DIR, extract_missing=False):
    """Scan custom sign directory structure: data/custom_signs/<sign_name>/<clip_id>.mp4/.npy."""
    data_dir = Path(data_dir)
    signs = {}
    if not data_dir.exists():
        return signs

    for sign_dir in sorted(data_dir.iterdir()):
        if not sign_dir.is_dir() or sign_dir.name.startswith("."):
            continue
        sign_name = sign_dir.name
        clips = list(sign_dir.glob("*.npy"))

        # Look for video files
        video_files = list(sign_dir.glob("*.webm")) + list(sign_dir.glob("*.mp4"))
        for vid_file in video_files:
            npy_file = vid_file.with_suffix(".npy")
            if npy_file.exists():
                if npy_file not in clips:
                    clips.append(npy_file)
            elif extract_missing:
                try:
                    coords = extract_video_landmarks(vid_file, target_frames=45)
                    np.save(npy_file, coords)
                    clips.append(npy_file)
                except Exception as exc:
                    print(f"Warning: could not extract landmarks for {vid_file}: {exc}")
            else:
                # Count the video even if npy extraction is deferred to training
                clips.append(vid_file)

        if clips:
            signs[sign_name] = sorted(list(set(clips)))
    return signs


class CustomLandmarkDataset(Dataset):
    """Dataset yielding (enhanced_features, label_idx) for custom + base samples."""

    def __init__(self, samples, augment=True, target_frames=45):
        self.samples = samples
        self.augment = augment
        self.target_frames = target_frames

    def __len__(self):
        return len(self.samples)

    def _augment(self, coords):
        T = coords.shape[0]
        pts = coords.reshape(T, -1, 3).copy()
        mask = np.any(pts != 0, axis=-1, keepdims=True)

        scale = np.random.uniform(0.90, 1.10)
        pts = np.where(mask, pts * scale, 0.0)

        theta = np.radians(np.random.uniform(-10.0, 10.0))
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rot_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)

        for t in range(T):
            xy = pts[t, :, :2]
            valid = np.any(xy != 0, axis=-1)
            pts[t, valid, :2] = np.dot(xy[valid], rot_mat)

        shift_xy = np.random.uniform(-0.025, 0.025, size=(1, 1, 2)).astype(np.float32)
        pts[:, :, :2] = np.where(mask[:, :, :2], pts[:, :, :2] + shift_xy, 0.0)

        noise = np.random.normal(0, 0.006, pts.shape).astype(np.float32)
        pts = np.where(mask, pts + noise, 0.0)

        # Mirror/handedness flip with 40% probability
        if np.random.random() < 0.4:
            pts[:, :, 0] = -pts[:, :, 0]
            left_hand = pts[:, 0:21, :].copy()
            right_hand = pts[:, 21:42, :].copy()
            pts[:, 0:21, :] = right_hand
            pts[:, 21:42, :] = left_hand

        return pts.reshape(T, -1).astype(np.float32)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        npy_path = Path(sample["path"])
        if npy_path.exists():
            coords = np.load(npy_path, allow_pickle=False)
        else:
            coords = np.zeros((self.target_frames, FEATURE_DIM), dtype=np.float32)

        # Ensure consistent temporal length across clips
        if coords.shape[0] != self.target_frames:
            coords = temporal_resample(coords, target_len=self.target_frames)

        if self.augment:
            coords = self._augment(coords)

        features = compute_enhanced_features(coords)
        return torch.from_numpy(features), sample["label"]


def train_custom_model(
    base_checkpoint_path=BASE_CHECKPOINT,
    custom_data_dir=CUSTOM_DATA_DIR,
    output_checkpoint=CUSTOM_CHECKPOINT,
    epochs=35,
    batch_size=16,
    lr=1e-3,
    device="auto",
    seed=42,
    progress_callback=None,
):
    """Fine-tune or train custom signs on top of the landmark model."""
    seed_everything(seed)
    out_dir = Path(output_checkpoint).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    if progress_callback:
        progress_callback("extracting", {"message": "Validating and extracting MediaPipe landmarks..."})

    # 1. Discover custom signs
    custom_signs = scan_custom_dataset(custom_data_dir, extract_missing=True)
    if not custom_signs:
        raise ValueError("No custom sign recordings found in " + str(custom_data_dir))

    # 2. Load base labels
    base_labels = []
    if LABELS_PATH.exists():
        with open(LABELS_PATH) as f:
            base_labels = json.load(f)
    elif Path(base_checkpoint_path).exists():
        chk = torch.load(base_checkpoint_path, map_location="cpu")
        base_labels = chk.get("labels", [])

    # Merged labels: base classes + custom classes
    custom_class_names = sorted(list(custom_signs.keys()))
    merged_labels = list(base_labels)
    for c_name in custom_class_names:
        if c_name not in merged_labels:
            merged_labels.append(c_name)

    total_classes = len(merged_labels)
    label_to_id = {name: idx for idx, name in enumerate(merged_labels)}

    if progress_callback:
        progress_callback("preparing", {
            "message": f"Organizing {len(custom_class_names)} custom sign(s) into vocabulary of {total_classes} classes...",
            "custom_classes": custom_class_names,
        })

    # 3. Build training dataset
    train_samples = []
    val_samples = []

    # Add custom samples
    for sign_name, clip_paths in custom_signs.items():
        sign_id = label_to_id[sign_name]
        paths = list(clip_paths)
        random.shuffle(paths)
        if len(paths) >= 4:
            split_idx = max(1, int(len(paths) * 0.25))
            val_paths = paths[:split_idx]
            tr_paths = paths[split_idx:]
        else:
            val_paths = paths
            tr_paths = paths

        for p in tr_paths:
            # Oversample custom signs so they get sufficient gradient representation
            repeat = max(2, 24 // len(tr_paths))
            for _ in range(repeat):
                train_samples.append({"path": str(p), "label": sign_id, "gloss": sign_name})
        for p in val_paths:
            val_samples.append({"path": str(p), "label": sign_id, "gloss": sign_name})

    # Add a representative subset of base classes from data/landmarks if available
    base_landmark_dir = Path("data/landmarks")
    if base_landmark_dir.exists():
        manifest_path = Path("reports/dataset/manifest.json")
        if manifest_path.exists():
            with open(manifest_path) as f:
                manifest = json.load(f)
            base_train = [s for s in manifest["samples"] if s["split"] == "train"]
            base_by_class = Counter()
            for s in base_train:
                if base_by_class[s["label"]] < 3:
                    npy = base_landmark_dir / f"{s['video_id']}.npy"
                    if npy.exists():
                        train_samples.append({"path": str(npy), "label": s["label"], "gloss": s["gloss"]})
                        base_by_class[s["label"]] += 1

    print(f"Custom training samples: {len(train_samples)}, validation samples: {len(val_samples)}")
    print(f"Total vocabulary: {total_classes} classes ({len(custom_class_names)} custom)")

    # 4. Device selection
    if device == "auto":
        dev = torch.device(
            "mps" if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    else:
        dev = torch.device(device)

    # 5. Model instantiation & weight transfer
    hidden_dim = 256
    lstm_layers = 2
    base_checkpoint_loaded = False

    if Path(base_checkpoint_path).is_file():
        try:
            chk = torch.load(base_checkpoint_path, map_location="cpu")
            st = chk["model_state"]
            if "input_proj.0.weight" in st:
                hidden_dim = st["input_proj.0.weight"].shape[0]
            lstm_layers = 3 if "lstm.weight_ih_l2" in st else 2
        except Exception as exc:
            print(f"Notice: could not inspect base checkpoint ({exc})")

    model = LandmarkClassifier(
        in_features=ENHANCED_FEATURE_DIM,
        num_classes=total_classes,
        hidden_dim=hidden_dim,
        lstm_layers=lstm_layers,
    )

    if Path(base_checkpoint_path).is_file():
        try:
            chk = torch.load(base_checkpoint_path, map_location="cpu")
            st = chk["model_state"]
            model_dict = model.state_dict()
            matched_count = 0
            for k, v in st.items():
                if k in model_dict and model_dict[k].shape == v.shape:
                    model_dict[k] = v.clone()
                    matched_count += 1
                elif k == "classifier.4.weight" and v.shape[1] == model_dict[k].shape[1]:
                    old_classes = v.shape[0]
                    model_dict[k][:old_classes] = v.clone()
                    matched_count += 1
                elif k == "classifier.4.bias" and len(v.shape) == 1:
                    old_classes = v.shape[0]
                    model_dict[k][:old_classes] = v.clone()
                    matched_count += 1
            model.load_state_dict(model_dict)
            base_checkpoint_loaded = True
            print(f"Successfully transferred {matched_count} layers from base model to custom model.")
        except Exception as exc:
            print(f"Notice: initialized fresh custom model ({exc})")

    model.to(dev)

    # 6. Dataloaders
    target_frames = 30
    train_ds = CustomLandmarkDataset(train_samples, augment=True, target_frames=target_frames)
    val_ds = CustomLandmarkDataset(val_samples, augment=False, target_frames=target_frames)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    criterion = FocalLoss(gamma=2.0, label_smoothing=0.08)

    # Differential learning rate: preserve backbone features, adapt classification head
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("classifier.4")]
    head_params = list(model.classifier[4].parameters())
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.15},
        {"params": head_params, "lr": lr * 1.5},
    ], weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_top1 = 0.0
    history = []

    print(f"\nStarting Custom Sign Training ({epochs} epochs)...")
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, scheduler, dev, mixup_prob=0.15)
        val_loss, val_top1, val_top5, _, _ = evaluate(model, val_loader, criterion, dev)

        is_best = val_top1 >= best_val_top1 or epoch == 1
        if is_best:
            best_val_top1 = val_top1
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "in_features": ENHANCED_FEATURE_DIM,
                    "hidden_dim": hidden_dim,
                    "lstm_layers": lstm_layers,
                    "num_classes": total_classes,
                    "labels": merged_labels,
                    "custom_classes": custom_class_names,
                    "best_val_top1": best_val_top1,
                    "target_frames": 45,
                },
                output_checkpoint,
            )

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_top1": val_top1,
        })

        if progress_callback:
            progress_callback("training", {
                "epoch": epoch,
                "max_epochs": epochs,
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_top1": val_top1,
                "message": f"Training Epoch {epoch}/{epochs} (Loss: {tr_loss:.4f}, Accuracy: {tr_acc*100:.1f}%)",
            })

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs:2d} | Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:5.1f}% | Val Top-1: {val_top1*100:5.1f}%")

    if progress_callback:
        progress_callback("finalizing", {"message": "Finalizing custom model artifact..."})

    # Save manifest
    manifest_info = {
        "updated_at": time.time(),
        "custom_signs": {
            k: len(v) for k, v in custom_signs.items()
        },
        "total_classes": total_classes,
        "custom_classes": custom_class_names,
        "labels": merged_labels,
        "best_val_top1": best_val_top1,
        "checkpoint": str(output_checkpoint),
    }
    with open(CUSTOM_MANIFEST, "w") as f:
        json.dump(manifest_info, f, indent=2)

    if progress_callback:
        progress_callback("complete", {
            "message": f"Model successfully trained with {len(custom_class_names)} custom sign(s)!",
            "custom_classes": custom_class_names,
            "val_top1": best_val_top1,
        })

    print(f"\nCustom model saved to {output_checkpoint} with {len(custom_class_names)} custom signs!")
    return manifest_info


if __name__ == "__main__":
    train_custom_model()

