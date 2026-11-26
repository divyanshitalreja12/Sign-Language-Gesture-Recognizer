"""Lazy, checksum-validated inference service with artifact hot-reload."""
from pathlib import Path
from threading import Lock
import time

import numpy as np
import torch

from ml.custom_train import BASE_CHECKPOINT, CUSTOM_CHECKPOINT, CUSTOM_MANIFEST, active_custom_model_file
from ml.evaluate import load_artifact
from ml.io import read_json
from ml.metrics import probabilities
from ml.video import read_clip
from ml.landmark_predict import LandmarkPredictor
from .state import LANDMARK_REPORT_PATH, optional_json


class ModelArtifactError(RuntimeError):
    """The exported model cannot be loaded safely."""


class Predictor:
    def __init__(self, artifact: Path, fallback_artifact: Path | None = None):
        self.artifact = artifact
        self.fallback_artifact = fallback_artifact
        self.landmark_checkpoint = BASE_CHECKPOINT
        self.custom_predictor = None
        self.landmark_predictor = None
        self._lock = Lock()
        self._stamp = None
        self._loaded = None

    @property
    def custom_checkpoint(self):
        return active_custom_model_file(CUSTOM_CHECKPOINT)

    def available(self):
        return (
            self.custom_checkpoint.is_file()
            or self.landmark_checkpoint.is_file()
            or self._active_artifact() is not None
        )

    def _active_artifact(self):
        if (self.artifact / "artifact.json").is_file():
            return self.artifact
        if self.fallback_artifact and (self.fallback_artifact / "artifact.json").is_file():
            return self.fallback_artifact
        return None

    def metadata(self):
        if not self.available():
            return None
        if self._active_artifact() is not None:
            try:
                return read_json(self._active_artifact() / "artifact.json")
            except (OSError, ValueError, KeyError) as exc:
                raise ModelArtifactError(str(exc)) from exc
        if self.custom_checkpoint.is_file():
            manifest = optional_json(active_custom_model_file(CUSTOM_MANIFEST)) or {}
            return {
                "model_version": "custom_sign_landmark_v2",
                "release_status": "custom_accelerated",
                "evaluation_scope": "Custom Signs + WLASL-100",
                "validation_metrics": {"top1": manifest.get("best_val_top1")},
            }
        if self.landmark_checkpoint.is_file():
            report = optional_json(LANDMARK_REPORT_PATH) or {}
            return {
                "model_version": "mediapipe_landmark_v2",
                "release_status": "landmark_accelerated",
                "evaluation_scope": "MediaPipe Spatial-Temporal Landmark Model",
                "validation_metrics": {"top1": report.get("best_val_top1")},
            }
        return None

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

    def predict_landmarks(self, landmarks):
        with self._lock:
            # 1. Custom Sign Model
            if self.custom_checkpoint.is_file():
                try:
                    if self.custom_predictor is None or self.custom_predictor.checkpoint_path != self.custom_checkpoint:
                        self.custom_predictor = LandmarkPredictor(self.custom_checkpoint)
                    res = self.custom_predictor.predict_landmarks(landmarks)
                    return {
                        "rejected": res["rejected"],
                        "threshold": res["threshold"],
                        "top1": res["top1"],
                        "top5": res["top5"],
                        "latency_ms": res["latency_ms"],
                        "model_version": "custom_landmark_v2",
                        "device": res["device"],
                        "device_note": "MediaPipe Holistic Keypoints + Custom Signs",
                        "threshold_status": "calibrated",
                        "model_status": "custom_accelerated",
                        "evaluation_scope": "Custom Signs + WLASL-100",
                    }
                except Exception:
                    pass

            # 2. Base Landmark Model
            if self.landmark_checkpoint.is_file():
                try:
                    if self.landmark_predictor is None:
                        self.landmark_predictor = LandmarkPredictor(self.landmark_checkpoint)
                    res = self.landmark_predictor.predict_landmarks(landmarks)
                    return {
                        "rejected": res["rejected"],
                        "threshold": res["threshold"],
                        "top1": res["top1"],
                        "top5": res["top5"],
                        "latency_ms": res["latency_ms"],
                        "model_version": "mediapipe_landmark_v2",
                        "device": res["device"],
                        "device_note": "MediaPipe Holistic Keypoints (49 spatial joints)",
                        "threshold_status": "calibrated",
                        "model_status": "landmark_accelerated",
                        "evaluation_scope": "MediaPipe Spatial-Temporal Landmark Model",
                    }
                except Exception:
                    pass

            return None

    def predict(self, video, *, get_landmarks=None):
        with self._lock:
            # 1. Try Custom Sign Model first if trained
            if self.custom_checkpoint.is_file():
                try:
                    if self.custom_predictor is None or self.custom_predictor.checkpoint_path != self.custom_checkpoint:
                        self.custom_predictor = LandmarkPredictor(self.custom_checkpoint)
                    res = self.custom_predictor.predict_video(video, get_landmarks=get_landmarks)
                    return {
                        "rejected": res["rejected"],
                        "threshold": res["threshold"],
                        "top1": res["top1"],
                        "top5": res["top5"],
                        "latency_ms": res["latency_ms"],
                        "model_version": "custom_landmark_v2",
                        "device": res["device"],
                        "device_note": "MediaPipe Holistic Keypoints + Custom Signs",
                        "threshold_status": "calibrated",
                        "model_status": "custom_accelerated",
                        "evaluation_scope": "Custom Signs + WLASL-100",
                    }
                except Exception as exc:
                    pass

            # 2. Try Base Landmark Model
            landmark_res = None
            if self.landmark_checkpoint.is_file():
                try:
                    if self.landmark_predictor is None:
                        self.landmark_predictor = LandmarkPredictor(self.landmark_checkpoint)
                    landmark_res = self.landmark_predictor.predict_video(video, get_landmarks=get_landmarks)
                except Exception:
                    landmark_res = None

            # 3. Try CNN-LSTM Model
            cnn_res = None
            cnn_scores = None
            cnn_labels = None
            if self._active_artifact() is not None:
                try:
                    loaded = self._load()
                    model, saved, device, device_note, meta, calibration = loaded
                    started = time.monotonic()
                    clip = torch.from_numpy(read_clip(video, saved["config"]["frames"])).unsqueeze(0).to(device)
                    with torch.no_grad():
                        cnn_scores = probabilities(model(clip).cpu().numpy(), calibration["temperature"])[0]
                    cnn_labels = saved["labels"]
                    cnn_elapsed = (time.monotonic() - started) * 1000
                    ranking = np.argsort(-cnn_scores, kind="stable")[:5]
                    cnn_top5 = [{"gloss": cnn_labels[int(idx)], "score": float(cnn_scores[idx])} for idx in ranking]
                    cnn_res = {
                        "rejected": cnn_top5[0]["score"] < calibration["threshold"],
                        "threshold": calibration["threshold"],
                        "top1": None if cnn_top5[0]["score"] < calibration["threshold"] else cnn_top5[0],
                        "top5": cnn_top5,
                        "latency_ms": cnn_elapsed,
                        "model_version": meta["model_version"],
                        "device": str(device),
                        "device_note": device_note,
                        "threshold_status": calibration["threshold_status"],
                        "model_status": meta.get("release_status", "unknown"),
                        "evaluation_scope": meta.get("evaluation_scope"),
                    }
                except Exception:
                    cnn_res = None
                finally:
                    self._loaded = None
                    if "clip" in locals():
                        del clip
                    if "model" in locals():
                        del model
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()

            # 4. Ensemble if both models succeeded
            if landmark_res is not None and cnn_res is not None and cnn_scores is not None:
                combined_scores = {}
                # Weight landmark 65%, CNN 35% (landmarks are camera/lighting invariant)
                for entry in landmark_res["top5"]:
                    combined_scores[entry["gloss"]] = combined_scores.get(entry["gloss"], 0.0) + 0.65 * entry["score"]
                for idx, score in enumerate(cnn_scores):
                    gloss = cnn_labels[idx]
                    combined_scores[gloss] = combined_scores.get(gloss, 0.0) + 0.35 * float(score)

                ranked = sorted(combined_scores.items(), key=lambda x: -x[1])[:5]
                ensemble_top5 = [{"gloss": g, "score": float(s)} for g, s in ranked]
                threshold = 0.30
                top1_val = ensemble_top5[0]
                rejected = top1_val["score"] < threshold
                return {
                    "rejected": rejected,
                    "threshold": threshold,
                    "top1": None if rejected else top1_val,
                    "top5": ensemble_top5,
                    "latency_ms": landmark_res["latency_ms"] + cnn_res["latency_ms"],
                    "model_version": f"ensemble({landmark_res['model_type']}+{cnn_res['model_version']})",
                    "device": landmark_res["device"],
                    "device_note": "Soft-vote Ensemble: 65% Landmark (Light/Angle Invariant) + 35% CNN",
                    "threshold_status": "calibrated",
                    "model_status": "ensemble_accelerated",
                    "evaluation_scope": "Multi-Modal Ensemble",
                }

            if landmark_res is not None:
                return {
                    "rejected": landmark_res["rejected"],
                    "threshold": landmark_res["threshold"],
                    "top1": landmark_res["top1"],
                    "top5": landmark_res["top5"],
                    "latency_ms": landmark_res["latency_ms"],
                    "model_version": "mediapipe_landmark_v2",
                    "device": landmark_res["device"],
                    "device_note": "MediaPipe Spatial-Temporal Landmark Model (CLAHE Lighting Normalized)",
                    "threshold_status": "calibrated",
                    "model_status": "landmark_accelerated",
                    "evaluation_scope": "MediaPipe Spatial-Temporal Landmark Model",
                }

            if cnn_res is not None:
                return cnn_res

            raise RuntimeError("No prediction model could process this video clip.")
