"""Inference module for MediaPipe Landmark Classifier."""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ml.landmark_model import LandmarkClassifier
from ml.landmarks import (
    ENHANCED_FEATURE_DIM,
    NUM_HAND_LANDMARKS,
    compute_enhanced_features,
    extract_inference_landmarks,
    temporal_resample,
)


class LandmarkPredictor:
    def __init__(self, checkpoint_path="artifacts/landmarks/best_landmark_model.pt", device="auto"):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = (
            torch.device(
                "mps"
                if torch.backends.mps.is_available()
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            if device == "auto"
            else torch.device(device)
        )
        self.model = None
        self.labels = None
        self.num_classes = None
        self.in_features = ENHANCED_FEATURE_DIM
        self._load()

    def is_available(self):
        return self.checkpoint_path.exists()

    def _load(self):
        if not self.is_available():
            return
        self._mtime = self.checkpoint_path.stat().st_mtime_ns
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.labels = checkpoint["labels"]
        self.num_classes = checkpoint["num_classes"]
        self.in_features = checkpoint.get("in_features", ENHANCED_FEATURE_DIM)
        state_dict = checkpoint["model_state"]

        # Infer architecture dimensions from checkpoint if not stored
        hidden_dim = checkpoint.get("hidden_dim")
        if hidden_dim is None and "input_proj.0.weight" in state_dict:
            hidden_dim = state_dict["input_proj.0.weight"].shape[0]
        else:
            hidden_dim = hidden_dim or 512

        lstm_layers = checkpoint.get("lstm_layers")
        if lstm_layers is None:
            lstm_layers = 3 if "lstm.weight_ih_l2" in state_dict else 2

        self.target_frames = checkpoint.get("target_frames", 45)
        self.model = LandmarkClassifier(
            in_features=self.in_features,
            num_classes=self.num_classes,
            hidden_dim=hidden_dim,
            lstm_layers=lstm_layers,
        )
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def embedding(self, sequence):
        """Represent one sign using the frozen base model's temporal encoder."""
        if not self.is_available():
            raise RuntimeError("Landmark model checkpoint not available")
        if self.model is None or self.checkpoint_path.stat().st_mtime_ns != self._mtime:
            self._load()
        if not np.any(np.abs(sequence[:, : 2 * NUM_HAND_LANDMARKS * 3]) > 1e-4):
            return None
        landmarks = temporal_resample(sequence, self.target_frames)
        if self.in_features == ENHANCED_FEATURE_DIM:
            landmarks = compute_enhanced_features(landmarks)
        x = torch.from_numpy(landmarks).unsqueeze(0).to(self.device)
        return F.normalize(self.model.encode(x), dim=1)[0].cpu().numpy()

    @torch.no_grad()
    def predict_landmarks(self, landmarks, threshold=0.20):
        if not self.is_available():
            raise RuntimeError("Landmark model checkpoint not available")

        current_mtime = self.checkpoint_path.stat().st_mtime_ns
        if self.model is None or getattr(self, "_mtime", None) != current_mtime:
            self._load()

        if self.model is None:
            raise RuntimeError("Landmark model could not be loaded")

        start = time.monotonic()
        if self.in_features == ENHANCED_FEATURE_DIM:
            feats = compute_enhanced_features(landmarks)
        else:
            feats = landmarks
        x = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
        ranking = np.argsort(-probs, kind="stable")[:5]
        top5 = [{"gloss": self.labels[idx], "score": float(probs[idx])} for idx in ranking]
        top1_score = top5[0]["score"]
        rejected = top1_score < threshold

        return {
            "rejected": rejected,
            "threshold": threshold,
            "top1": None if rejected else top5[0],
            "top5": top5,
            "latency_ms": (time.monotonic() - start) * 1000,
            "model_type": "mediapipe_spatial_temporal_bilstm",
            "device": str(self.device),
        }

    @torch.no_grad()
    def predict_video(self, video_path, threshold=0.20, *, get_landmarks=None):
        if not self.is_available():
            raise RuntimeError("Landmark model checkpoint not available")

        current_mtime = self.checkpoint_path.stat().st_mtime_ns
        if self.model is None or getattr(self, "_mtime", None) != current_mtime:
            self._load()

        if self.model is None:
            raise RuntimeError("Landmark model could not be loaded")

        start = time.monotonic()
        target_frames = getattr(self, "target_frames", 45)
        sequence = (
            extract_inference_landmarks(video_path) if get_landmarks is None else get_landmarks()
        )
        hand_coordinates = sequence[:, : 2 * NUM_HAND_LANDMARKS * 3]
        top5 = []
        if np.any(np.abs(hand_coordinates) > 1e-4):
            landmarks = temporal_resample(sequence, target_frames)
            if self.in_features == ENHANCED_FEATURE_DIM:
                landmarks = compute_enhanced_features(landmarks)
            x = torch.from_numpy(landmarks).unsqueeze(0).to(self.device)
            logits = self.model(x)
            probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
            ranking = np.argsort(-probs, kind="stable")[:5]
            top5 = [{"gloss": self.labels[idx], "score": float(probs[idx])} for idx in ranking]

        rejected = not top5 or top5[0]["score"] < threshold

        return {
            "rejected": rejected,
            "threshold": threshold,
            "top1": None if rejected else top5[0],
            "top5": top5,
            "latency_ms": (time.monotonic() - start) * 1000,
            "model_type": "mediapipe_spatial_temporal_bilstm",
            "device": str(self.device),
        }
