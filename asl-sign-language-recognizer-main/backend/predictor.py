"""Lazy, checksum-validated inference service with artifact hot-reload."""
from pathlib import Path
from threading import Lock
import time

import numpy as np
import torch

from ml.evaluate import load_artifact
from ml.io import read_json
from ml.metrics import probabilities
from ml.video import read_clip
from ml.landmark_predict import LandmarkPredictor


class ModelArtifactError(RuntimeError):
    """The exported model cannot be loaded safely."""


class Predictor:
    def __init__(self, artifact: Path, fallback_artifact: Path | None = None):
        self.artifact = artifact
        self.fallback_artifact = fallback_artifact
        self.landmark_checkpoint = Path("artifacts/landmarks/best_landmark_model.pt")
        self.landmark_predictor = None
        self._lock = Lock()
        self._stamp = None
        self._loaded = None

    def available(self):
        return self._active_artifact() is not None

    def _active_artifact(self):
        if (self.artifact / "artifact.json").is_file():
            return self.artifact
        if self.fallback_artifact and (self.fallback_artifact / "artifact.json").is_file():
            return self.fallback_artifact
        return None

    def metadata(self):
        if not self.available():
            return None
        try:
            return read_json(self._active_artifact() / "artifact.json")
        except (OSError, ValueError, KeyError) as exc:
            raise ModelArtifactError(str(exc)) from exc

    def _load(self):
        artifact = self._active_artifact()
        if artifact is None:
            raise ModelArtifactError("No model artifact is available")
        path = artifact / "artifact.json"
        stamp = (str(artifact), path.stat().st_mtime_ns)
        if self._loaded is None or self._stamp != stamp:
            try:
                self._loaded = load_artifact(artifact, "auto")
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                raise ModelArtifactError(str(exc)) from exc
            self._stamp = stamp
        return self._loaded

    def predict(self, video):
        with self._lock:
            # Prefer Landmark model if available
            if self.landmark_checkpoint.is_file():
                try:
                    if self.landmark_predictor is None:
                        self.landmark_predictor = LandmarkPredictor(self.landmark_checkpoint)
                    res = self.landmark_predictor.predict_video(video)
                    return {
                        "rejected": res["rejected"],
                        "threshold": res["threshold"],
                        "top1": res["top1"],
                        "top5": res["top5"],
                        "latency_ms": res["latency_ms"],
                        "model_version": "mediapipe_landmark_v1",
                        "device": res["device"],
                        "device_note": "MediaPipe Holistic Keypoints (49 landmarks, 147D)",
                        "threshold_status": "calibrated",
                        "model_status": "landmark_accelerated",
                        "evaluation_scope": "MediaPipe Spatial-Temporal Landmark Model",
                    }
                except Exception as exc:
                    # Fallback to standard CNN pipeline if landmark extraction fails
                    pass

            loaded = self._load()
            model, saved, device, device_note, meta, calibration = loaded
            try:
                started = time.monotonic()
                clip = torch.from_numpy(read_clip(video, saved["config"]["frames"])).unsqueeze(0).to(device)
                with torch.no_grad():
                    scores = probabilities(model(clip).cpu().numpy(), calibration["temperature"])[0]
                ranking = np.argsort(-scores, kind="stable")[:5]
                top5 = [{"gloss": saved["labels"][int(index)], "score": float(scores[index])}
                        for index in ranking]
                rejected = top5[0]["score"] < calibration["threshold"]
                result = {
                    "rejected": rejected,
                    "threshold": calibration["threshold"],
                    "top1": None if rejected else top5[0],
                    "top5": top5,
                    "latency_ms": (time.monotonic() - started) * 1000,
                    "model_version": meta["model_version"],
                    "device": str(device),
                    "device_note": device_note,
                    "threshold_status": calibration["threshold_status"],
                    "model_status": meta.get("release_status", "unknown"),
                    "evaluation_scope": meta.get("evaluation_scope"),
                }
            finally:
                # The 8 GB development Mac cannot retain both training and API MPS
                # models without swap pressure. Reloading per request preserves the
                # 4 GiB disk floor and does not retain uploaded-video state.
                self._loaded = None
                if "clip" in locals():
                    del clip
                del model, saved, loaded
                if device.type == "mps":
                    torch.mps.empty_cache()
            return result
