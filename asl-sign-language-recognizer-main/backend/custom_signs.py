"""Custom-sign recordings and training lifecycle."""

import re
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from ml.custom_train import (
    SAMPLES_PER_SESSION,
    CustomSignStore,
    group_sessions,
    split_sessions,
    train_custom_model,
)
from ml.io import write_json
from ml.landmarks import NUM_HAND_LANDMARKS

from .errors import ServiceError
from .predictor import CustomModelUnavailable
from .state import LABELS_PATH, optional_json
from .uploads import copy_bounded_video, video_suffix


@dataclass(frozen=True)
class RecordingUpload:
    sign_name: str
    file: BinaryIO
    filename: str | None
    session_id: str | None


def normalize_sign_name(name):
    return re.sub(r"[^a-zA-Z0-9_\- ]", "", name).strip().lower().replace(" ", "_")


def has_trainable_sign(snapshot):
    base_labels = set(optional_json(LABELS_PATH) or [])
    return any(
        label not in base_labels and split_sessions(clips) is not None
        for label, clips in snapshot.recordings.items()
    )


class CustomSignService:
    """Own the training state under the recording store's lock."""

    def __init__(self, store: CustomSignStore, *, train_model=train_custom_model):
        self.store = store
        self.train_model = train_model
        self._retrain_requested = False
        self._state = {
            "status": "idle",
            "epoch": 0,
            "max_epochs": 0,
            "train_loss": 0.0,
            "val_top1": 0.0,
            "error": None,
            "updated_at": 0,
            "custom_classes": [],
            "unvalidated_classes": [],
        }

    def _public_status(self, artifact):
        status = dict(self._state)
        if status["status"] == "complete" and artifact is None:
            status.update(
                status="idle",
                phase="idle",
                message="Train the current recordings to enable custom recognition.",
            )
        elif status["status"] == "idle" and artifact is not None:
            status.update(
                status="complete", phase="complete", message="Custom recognition is ready."
            )
        status["custom_classes"] = sorted(artifact["heads"]) if artifact else []
        status["unvalidated_classes"] = artifact.get("unvalidated_classes", []) if artifact else []
        return status

    def list_signs(self):
        with self.store.lock:
            snapshot = self.store.snapshot()
            artifact = self.store.active(snapshot)
            base_labels = set(optional_json(LABELS_PATH) or [])
            items = [
                {
                    "name": label,
                    "sample_count": len(recordings),
                    "clips": [clip.path.name for clip in recordings],
                    "session_samples": {
                        session: len(clips) for session, clips in group_sessions(recordings).items()
                    },
                    "reserved": label in base_labels,
                    "training_ready": label not in base_labels
                    and split_sessions(recordings) is not None,
                    "trained": artifact is not None and label in artifact["heads"],
                }
                for label, recordings in snapshot.recordings.items()
            ]
            manifest = (
                {
                    "custom_classes": sorted(artifact["heads"]),
                    "unvalidated_classes": artifact.get("unvalidated_classes", []),
                    "revision": artifact["revision"],
                    "updated_at": artifact.get("updated_at"),
                }
                if artifact
                else {}
            )
            return {
                "count": len(items),
                "samples_per_session": SAMPLES_PER_SESSION,
                "signs": items,
                "model_trained": artifact is not None,
                "manifest": manifest,
                "training_state": self._public_status(artifact),
            }

    def record(self, upload: RecordingUpload, extract_landmarks):
        clean_name = normalize_sign_name(upload.sign_name)
        if not clean_name:
            raise ServiceError(
                422, "Invalid sign name. Use letters, numbers, and hyphens/underscores."
            )
        if clean_name in (optional_json(LABELS_PATH) or []):
            raise ServiceError(
                409, "This name already belongs to a standard ASL sign. Choose a different name."
            )
        try:
            session = str(uuid.UUID(upload.session_id)) if upload.session_id else "legacy"
        except ValueError as exc:
            raise ServiceError(422, "Invalid recording session.") from exc

        data_dir = self.store.data_dir
        sign_dir = data_dir / clean_name
        with self.store.lock:
            original_directory = sign_dir.stat().st_ino if sign_dir.is_dir() else None
            data_dir.mkdir(parents=True, exist_ok=True)

        suffix = video_suffix(upload.filename)
        clip_id = f"{time.time_ns()}_{uuid.uuid4().hex[:8]}"

        try:
            with tempfile.TemporaryDirectory(prefix=".recording-", dir=data_dir) as scratch:
                video_path = Path(scratch) / f"{clip_id}{suffix}"
                with video_path.open("wb") as output:
                    size = copy_bounded_video(upload.file, output, "Video exceeds the 50 MB limit")
                if size == 0:
                    raise ServiceError(422, "Uploaded video was empty")
                try:
                    coordinates = extract_landmarks(video_path)
                except (ValueError, RuntimeError) as exc:
                    raise ServiceError(422, f"Video could not be processed: {exc}") from exc
                if not np.any(np.abs(coordinates[:, : 2 * NUM_HAND_LANDMARKS * 3]) > 1e-4):
                    raise ServiceError(
                        422, "No hands were detected. Keep your hands in view and record again."
                    )
                np.save(video_path.with_suffix(".npy"), coordinates)
                write_json(video_path.with_suffix(".json"), {"session": session})

                with self.store.lock:
                    if original_directory is not None and (
                        not sign_dir.is_dir() or sign_dir.stat().st_ino != original_directory
                    ):
                        raise ServiceError(
                            409, "This sign was deleted while recording. Start a new recording."
                        )
                    sign_dir.mkdir(exist_ok=True)
                    published = []
                    try:
                        for path in (
                            video_path.with_suffix(".json"),
                            video_path.with_suffix(".npy"),
                            video_path,
                        ):
                            destination = sign_dir / path.name
                            path.replace(destination)
                            published.append(destination)
                    except OSError:
                        for path in published:
                            path.unlink(missing_ok=True)
                        raise
                    total_samples = len(self.store.snapshot().recordings[clean_name])
        finally:
            upload.file.close()

        return {
            "status": "saved",
            "sign_name": clean_name,
            "clip_id": clip_id,
            "total_samples": total_samples,
        }

    def _start_training(self, snapshot):
        self._state.update(
            status="running",
            phase="starting",
            message="Preparing custom recordings.",
            error=None,
            epoch=0,
            max_epochs=0,
            custom_classes=[],
            unvalidated_classes=[],
            updated_at=time.time(),
        )

        def run_job():
            def on_progress(phase, details):
                with self.store.lock:
                    if self._retrain_requested:
                        raise CustomModelUnavailable("Custom recordings changed during training.")
                    self._state.update(phase=phase, updated_at=time.time(), **details)

            artifact = None
            error = None
            try:
                artifact = self.train_model(self.store, snapshot, on_progress)
            except Exception as exc:
                # Report background failures through the polling endpoint.
                error = str(exc)

            with self.store.lock:
                current = self.store.snapshot()
                changed = snapshot.revision != current.revision
                try:
                    if not changed and artifact is not None and not self.store.publish(artifact):
                        changed = True
                except OSError as exc:
                    error = str(exc)
                if changed:
                    self._state.update(
                        status="idle",
                        phase="idle",
                        error=None,
                        message="Recordings changed. Train the current custom signs.",
                    )
                elif error is not None:
                    self._state.update(status="failed", phase="failed", error=error, message=error)
                else:
                    count = len(artifact["heads"])
                    self._state.update(
                        status="complete",
                        phase="complete",
                        error=None,
                        message=f"Custom recognition is ready for {count} sign(s).",
                        unvalidated_classes=artifact["unvalidated_classes"],
                    )
                self._state["updated_at"] = time.time()
                start_again = self._retrain_requested and has_trainable_sign(current)
                self._retrain_requested = False
                if start_again:
                    self._start_training(current)

        threading.Thread(target=run_job, daemon=True).start()

    def delete(self, sign_name: str):
        clean_name = normalize_sign_name(sign_name)
        if not clean_name:
            raise ServiceError(400, "Invalid sign name")
        with self.store.lock:
            sign_dir = self.store.data_dir / clean_name
            if not sign_dir.is_dir():
                raise ServiceError(404, f"Custom sign '{clean_name}' does not exist")
            removed = sign_dir.with_name(f".deleted-{uuid.uuid4().hex}")
            sign_dir.replace(removed)
            self.store.artifact.unlink(missing_ok=True)
            snapshot = self.store.snapshot()
            if self._state["status"] == "running":
                self._retrain_requested = True
                self._state["message"] = (
                    "Recordings changed. Restarting training for the remaining signs."
                )
            elif has_trainable_sign(snapshot):
                self._start_training(snapshot)
            else:
                self._state.update(
                    status="idle",
                    phase="idle",
                    error=None,
                    message="Custom sign deleted.",
                    custom_classes=[],
                    unvalidated_classes=[],
                    updated_at=time.time(),
                )
        shutil.rmtree(removed)
        return {"status": "deleted", "sign_name": clean_name}

    def train(self):
        with self.store.lock:
            snapshot = self.store.snapshot()
            if not snapshot.recordings:
                raise ServiceError(400, "No custom signs to train. Record a custom sign first.")
            if self._state["status"] == "running":
                return {"status": "already_running", "message": "Training is already in progress"}
            if not has_trainable_sign(snapshot):
                raise ServiceError(
                    422, "Record at least two clips in each of two sessions for a custom sign."
                )
            self._start_training(snapshot)
            return {"status": "started", "message": "Started validating custom signs."}

    def status(self):
        with self.store.lock:
            return self._public_status(self.store.active())
