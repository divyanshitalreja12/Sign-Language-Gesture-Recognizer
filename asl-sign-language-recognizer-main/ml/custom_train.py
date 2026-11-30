"""Fit and publish custom-sign heads using a frozen ASL landmark encoder."""

import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import RLock

import numpy as np

from ml.curriculum import CUSTOM_SIGNS_DIR, WEB_VIDEOS_DIR
from ml.io import fingerprint, read_json, sha256, write_json
from ml.landmark_predict import LandmarkPredictor
from ml.landmarks import FEATURE_DIM, extract_inference_landmarks

CUSTOM_DATA_DIR = CUSTOM_SIGNS_DIR
BASE_CHECKPOINT = Path("artifacts/landmarks/best_landmark_model.pt")
CUSTOM_MODEL_DIR = (
    CUSTOM_DATA_DIR.parent / "models"
    if os.getenv("SIGNSCOPE_DATA_DIR")
    else Path("artifacts/landmarks")
)
CUSTOM_HEADS = CUSTOM_MODEL_DIR / "custom_heads.json"
VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".avi"}
SCHEMA_VERSION = 1
SAMPLES_PER_SESSION = 2


def scan_custom_dataset(data_dir=CUSTOM_DATA_DIR):
    """List published recordings, preferring the landmarks for each clip."""
    signs = {}
    if not data_dir.exists():
        return signs
    for directory in sorted(data_dir.iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        clips = {}
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                clips.setdefault(path.stem, path)
        for path in sorted(directory.glob("*.npy")):
            clips[path.stem] = path
        if clips:
            signs[directory.name] = sorted(clips.values())
    return signs


@dataclass(frozen=True)
class Recording:
    path: Path
    session: str


@dataclass(frozen=True)
class CustomSnapshot:
    recordings: dict[str, tuple[Recording, ...]]
    revision: str


@lru_cache(maxsize=4)
def _checkpoint_hash(path: Path, mtime_ns: int, size: int):
    return sha256(path)


class CustomSignStore:
    def __init__(
        self, data_dir=CUSTOM_DATA_DIR, artifact=CUSTOM_HEADS, base_checkpoint=BASE_CHECKPOINT
    ):
        self.data_dir = Path(data_dir)
        self.artifact = Path(artifact)
        self.base_checkpoint = Path(base_checkpoint)
        self.lock = RLock()

    def base_identity(self):
        stat = self.base_checkpoint.stat()
        return _checkpoint_hash(self.base_checkpoint, stat.st_mtime_ns, stat.st_size)

    def snapshot(self):
        recordings = {}
        identity = {}
        for label, paths in scan_custom_dataset(self.data_dir).items():
            sign_recordings = []
            sign_identity = []
            for path in paths:
                try:
                    metadata = read_json(path.with_suffix(".json"))
                except (OSError, ValueError):
                    metadata = {}
                session = metadata.get("session") if isinstance(metadata, dict) else None
                if not isinstance(session, str) or not session:
                    session = "legacy"
                stat = path.stat()
                sign_recordings.append(Recording(path, session))
                sign_identity.append((path.name, session, stat.st_size, stat.st_mtime_ns))
            recordings[label] = tuple(sign_recordings)
            identity[label] = sign_identity
        return CustomSnapshot(recordings, fingerprint(identity))

    def active(self, snapshot=None):
        with self.lock:
            snapshot = snapshot if snapshot is not None else self.snapshot()
            if not snapshot.recordings:
                return None
            try:
                artifact = read_json(self.artifact)
                if (
                    artifact["schema"] != SCHEMA_VERSION
                    or artifact["revision"] != snapshot.revision
                    or artifact["base"] != self.base_identity()
                    or not artifact["heads"]
                    or not set(artifact["heads"]).issubset(snapshot.recordings)
                ):
                    return None
            except (OSError, ValueError, TypeError, KeyError):
                return None
            return artifact

    def publish(self, artifact):
        with self.lock:
            if (
                self.snapshot().revision != artifact["revision"]
                or self.base_identity() != artifact["base"]
            ):
                return False
            write_json(self.artifact, artifact)
            return True


def group_sessions(recordings):
    sessions = {}
    for recording in recordings:
        sessions.setdefault(recording.session, []).append(recording)
    return sessions


def split_sessions(recordings):
    sessions = group_sessions(recordings)
    for validation in reversed(list(sessions)):
        held_out = sessions[validation]
        training = [
            clip for name, clips in sessions.items() if name != validation for clip in clips
        ]
        has_training_session = any(
            len(clips) >= SAMPLES_PER_SESSION
            for name, clips in sessions.items()
            if name != validation
        )
        if len(held_out) >= SAMPLES_PER_SESSION and has_training_session:
            return training, held_out
    return None


def _sequence(path):
    if path.suffix == ".npy":
        sequence = np.load(path, allow_pickle=False)
        if (
            sequence.ndim != 2
            or sequence.shape[1] != FEATURE_DIM
            or not np.isfinite(sequence).all()
        ):
            raise ValueError(f"Invalid landmarks for {path.name}")
        return sequence.astype(np.float32, copy=False)
    return extract_inference_landmarks(path)


def _fit_head(positives, held_out, negatives, validation_negatives):
    """Distinguish a custom sign from its closest negative examples."""
    center = np.mean(positives, axis=0)
    hardest = negatives[np.argsort(negatives @ center)[-min(8, len(negatives)) :]]
    weights = center - np.mean(hardest, axis=0)
    norm = np.linalg.norm(weights)
    if norm < 1e-6:
        return None
    weights = weights / norm
    threshold = float(np.max(validation_negatives @ weights)) + 0.02
    weakest_positive = float(np.min(np.asarray(held_out) @ weights))
    if weakest_positive <= threshold:
        return None
    return {
        "weights": weights.tolist(),
        "threshold": (max(-1.0, threshold) + 1.0) / 2.0,
        "validation_clips": len(held_out),
    }


def _background_embeddings(store, encoder, base_identity, progress_callback):
    labels = set(encoder.labels)
    references = sorted(path for path in WEB_VIDEOS_DIR.glob("*.mp4") if path.stem in labels)
    identity = fingerprint(
        {
            "schema": SCHEMA_VERSION,
            "base": base_identity,
            "references": [(path.name, sha256(path)) for path in references],
        }
    )
    cache_path = store.artifact.with_name("asl_negative_embeddings.json")
    try:
        cached = read_json(cache_path)
        if cached["identity"] == identity:
            training = np.asarray(cached["training"], dtype=np.float32)
            validation = np.asarray(cached["validation"], dtype=np.float32)
            dimensions = encoder.model.hidden_dim * 2
            if all(
                group.ndim == 2
                and group.shape[1] == dimensions
                and len(group) >= 2
                and np.isfinite(group).all()
                for group in (training, validation)
            ):
                progress_callback(
                    "preparing", {"message": "Checking against saved ASL reference embeddings."}
                )
                return list(training), list(validation)
    except (OSError, ValueError, TypeError, KeyError):
        pass

    training = []
    validation = []
    for index, path in enumerate(references):
        progress_callback(
            "preparing",
            {
                "epoch": index + 1,
                "max_epochs": len(references),
                "message": f"Checking custom signs against ASL reference clips ({index + 1}/{len(references)}).",
            },
        )
        try:
            embedding = encoder.embedding(_sequence(path))
        except (ValueError, RuntimeError):
            continue
        if embedding is not None:
            (validation if index % 4 == 0 else training).append(embedding)
    if len(training) < 2 or len(validation) < 2:
        raise ValueError(
            "Custom training requires usable ASL reference clips for training and validation."
        )

    write_json(
        cache_path,
        {
            "identity": identity,
            "training": np.asarray(training).tolist(),
            "validation": np.asarray(validation).tolist(),
        },
    )
    return training, validation


def train_custom_model(store, snapshot, progress_callback):
    """Fit a separate layer and return its artifact without publishing it."""
    base_identity = store.base_identity()
    encoder = LandmarkPredictor(store.base_checkpoint, device="cpu")
    base_labels = set(encoder.labels)
    pairs = {}
    for label, recordings in snapshot.recordings.items():
        split = split_sessions(recordings)
        if split is None or label in base_labels:
            continue
        positive_sets = []
        for group in split:
            embeddings = []
            for recording in group:
                try:
                    embedding = encoder.embedding(_sequence(recording.path))
                except (OSError, ValueError, RuntimeError):
                    continue
                if embedding is not None:
                    embeddings.append(embedding)
            positive_sets.append(embeddings)
        if all(len(group) >= SAMPLES_PER_SESSION for group in positive_sets):
            pairs[label] = positive_sets

    if not pairs:
        raise ValueError(
            "Record at least two clips with visible hands in each of two sessions for a custom sign."
        )

    background_train, background_validation = _background_embeddings(
        store, encoder, base_identity, progress_callback
    )

    heads = {}
    for label, (positives, held_out) in pairs.items():
        negatives = background_train + [
            embedding
            for other, (train, _) in pairs.items()
            if other != label
            for embedding in train
        ]
        validation_negatives = background_validation + [
            embedding
            for other, (_, validation) in pairs.items()
            if other != label
            for embedding in validation
        ]
        head = _fit_head(
            positives, held_out, np.asarray(negatives), np.asarray(validation_negatives)
        )
        if head is not None:
            heads[label] = head

    if not heads:
        raise ValueError(
            "Custom signs were too close to other signs in validation. Record another session with clearer examples."
        )

    return {
        "schema": SCHEMA_VERSION,
        "revision": snapshot.revision,
        "base": base_identity,
        "heads": heads,
        "updated_at": time.time(),
        "unvalidated_classes": sorted(set(snapshot.recordings) - set(heads)),
    }


def score_custom_heads(artifact, embedding):
    if embedding is None:
        return []
    candidates = []
    for label, head in artifact["heads"].items():
        score = float(np.clip((np.dot(head["weights"], embedding) + 1.0) / 2.0, 0.0, 1.0))
        if score >= head["threshold"]:
            candidates.append({"gloss": label, "score": score})
    return sorted(candidates, key=lambda candidate: -candidate["score"])[:5]


if __name__ == "__main__":
    store = CustomSignStore()
    artifact = train_custom_model(
        store, store.snapshot(), lambda _, progress: print(progress["message"])
    )
    if not store.publish(artifact):
        raise SystemExit("Custom recordings changed during training. Run training again.")
