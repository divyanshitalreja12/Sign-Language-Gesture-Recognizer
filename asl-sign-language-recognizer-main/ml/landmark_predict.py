"""Inference module for MediaPipe Landmark Classifier."""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from ml.landmark_model import LandmarkClassifier
from ml.landmarks import extract_video_landmarks, FEATURE_DIM


class LandmarkPredictor:
    def __init__(self, checkpoint_path="artifacts/landmarks/best_landmark_model.pt", device="auto"):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        ) if device == "auto" else torch.device(device)
        self.model = None
        self.labels = None
        self.num_classes = None
        self._load()

    def is_available(self):
        return self.checkpoint_path.exists()

    def _load(self):
        if not self.is_available():
            return
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.labels = checkpoint["labels"]
        self.num_classes = checkpoint["num_classes"]
        self.model = LandmarkClassifier(in_features=FEATURE_DIM, num_classes=self.num_classes)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_video(self, video_path, threshold=0.35):
        if not self.is_available() or self.model is None:
            self._load()
        if self.model is None:
            raise RuntimeError("Landmark model checkpoint not available")

        start = time.monotonic()
        landmarks = extract_video_landmarks(video_path, target_frames=30)
        x = torch.from_numpy(landmarks).unsqueeze(0).to(self.device)

        logits = self.model(x)
        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
        elapsed_ms = (time.monotonic() - start) * 1000

        ranking = np.argsort(-probs, kind="stable")[:5]
        top5 = [{"gloss": self.labels[idx], "score": float(probs[idx])} for idx in ranking]
        top1_score = top5[0]["score"]
        rejected = top1_score < threshold

        return {
            "rejected": rejected,
            "threshold": threshold,
            "top1": None if rejected else top5[0],
            "top5": top5,
            "latency_ms": elapsed_ms,
            "model_type": "mediapipe_spatial_temporal_bilstm",
            "device": str(self.device),
        }
