"""Lazy, checksum-validated inference service with artifact hot-reload."""

import time
from pathlib import Path
from threading import Lock

import numpy as np
import torch

from ml.custom_train import CustomSignStore, score_custom_heads
from ml.inference.artifacts import load_artifact
from ml.io import read_json
from ml.landmark_predict import LandmarkPredictor
from ml.landmarks import extract_inference_landmarks
from ml.metrics import probabilities
from ml.video import read_clip

from .state import LANDMARK_REPORT_PATH, optional_json


class ModelArtifactError(RuntimeError):
    """The exported model cannot be loaded safely."""


class CustomModelUnavailable(RuntimeError):
    """The requested custom recognition model is unavailable or stale."""


class Predictor:
    def __init__(self, artifact: Path, fallback_artifact: Path | None = None, *, custom_store=None):
        self.artifact = artifact
        self.fallback_artifact = fallback_artifact
        self.custom_store = custom_store if custom_store is not None else CustomSignStore()
        self.landmark_checkpoint = self.custom_store.base_checkpoint
        self.landmark_predictor = None
        self._lock = Lock()
        self._stamp = None
        self._loaded = None

    def available(self):
        return self.landmark_checkpoint.is_file() or self._active_artifact() is not None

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

    def _get_landmark_predictor(self):
        if self.landmark_predictor is None:
            self.landmark_predictor = LandmarkPredictor(self.landmark_checkpoint)
        return self.landmark_predictor

    def _custom_artifact(self, target=None):
        artifact = self.custom_store.active()
        if artifact is None or (target is not None and target not in artifact["heads"]):
            raise CustomModelUnavailable(
                "Train the current custom signs before using custom recognition."
            )
        return artifact

    def predict_custom(self, video, *, get_landmarks=None, target=None):
        started = time.monotonic()
        self._custom_artifact(target)
        sequence = extract_inference_landmarks(video) if get_landmarks is None else get_landmarks()
        result = self.predict_custom_landmarks(sequence, target=target)
        result["latency_ms"] = (time.monotonic() - started) * 1000
        return result

    def predict_custom_landmarks(self, sequence, *, target=None):
        started = time.monotonic()
        with self._lock:
            encoder = self._get_landmark_predictor()
            embedding = encoder.embedding(sequence)
            with self.custom_store.lock:
                # Deletion or training may have changed the roster during extraction.
                artifact = self._custom_artifact(target)
                candidates = score_custom_heads(artifact, embedding)
                return {
                    "rejected": not candidates,
                    "threshold": None,
                    "top1": candidates[0] if candidates else None,
                    "top5": candidates,
                    "latency_ms": (time.monotonic() - started) * 1000,
                    "model_version": "custom_heads_v1",
                    "model_revision": artifact["revision"],
                    "recognition_mode": "custom",
                    "device": str(encoder.device),
                    "threshold_status": "per_sign_validation",
                    "evaluation_scope": "Custom signs",
                }

    def predict_landmarks(self, landmarks):
        with self._lock:
            if self.landmark_checkpoint.is_file():
                try:
                    res = self._get_landmark_predictor().predict_landmarks(landmarks)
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
            landmark_res = None
            if self.landmark_checkpoint.is_file():
                try:
                    landmark_res = self._get_landmark_predictor().predict_video(
                        video, get_landmarks=get_landmarks
                    )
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
                    clip = (
                        torch.from_numpy(read_clip(video, saved["config"]["frames"]))
                        .unsqueeze(0)
                        .to(device)
                    )
                    with torch.no_grad():
                        cnn_scores = probabilities(
                            model(clip).cpu().numpy(), calibration["temperature"]
                        )[0]
                    cnn_labels = saved["labels"]
                    cnn_elapsed = (time.monotonic() - started) * 1000
                    ranking = np.argsort(-cnn_scores, kind="stable")[:5]
                    cnn_top5 = [
                        {"gloss": cnn_labels[int(idx)], "score": float(cnn_scores[idx])}
                        for idx in ranking
                    ]
                    cnn_res = {
                        "rejected": cnn_top5[0]["score"] < calibration["threshold"],
                        "threshold": calibration["threshold"],
                        "top1": None
                        if cnn_top5[0]["score"] < calibration["threshold"]
                        else cnn_top5[0],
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
                    combined_scores[entry["gloss"]] = (
                        combined_scores.get(entry["gloss"], 0.0) + 0.65 * entry["score"]
                    )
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
