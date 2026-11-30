from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.custom_signs import CustomSignService
from backend.predictor import Predictor
from backend.services import default_services
from ml.custom_train import SCHEMA_VERSION, CustomSignStore, _fit_head, score_custom_heads
from ml.io import write_json
from ml.landmarks import FEATURE_DIM

VIDEO = {"video": ("clip.mp4", b"sample video", "video/mp4")}


@pytest.fixture
def store(tmp_path):
    base = tmp_path / "base.pt"
    base.write_bytes(b"base checkpoint")
    return CustomSignStore(tmp_path / "signs", tmp_path / "models/custom_heads.json", base)


@pytest.fixture
def client(tmp_path, monkeypatch, store):
    predictor = Predictor(tmp_path / "experiments", custom_store=store)

    class Encoder:
        device = "cpu"

        def embedding(self, _):
            return np.array([1.0, 0.0])

        def predict_video(self, *_args, **_kwargs):
            book = {"gloss": "book", "score": 0.9}
            return {
                "rejected": False,
                "threshold": 0.2,
                "top1": book,
                "top5": [book],
                "latency_ms": 5,
                "device": self.device,
            }

    predictor.landmark_predictor = Encoder()
    monkeypatch.setattr("backend.predictor.extract_inference_landmarks", lambda _: None)
    services = replace(
        default_services(), predictor=predictor, custom_signs=CustomSignService(store)
    )
    return TestClient(create_app(services))


def _recordings(store, label, sessions=("original", "held-out"), prefix="clip"):
    directory = store.data_dir / label
    directory.mkdir(parents=True, exist_ok=True)
    for session in sessions:
        for number in range(2):
            clip = directory / f"{prefix}-{session}-{number}"
            clip.with_suffix(".mp4").write_bytes(b"video")
            write_json(clip.with_suffix(".json"), {"session": session})


def _artifact(store, snapshot, *, labels=None):
    labels = labels if labels is not None else snapshot.recordings
    return {
        "schema": SCHEMA_VERSION,
        "base": store.base_identity(),
        "revision": snapshot.revision,
        "heads": {
            label: {"weights": [1.0, 0.0], "threshold": 0.9, "validation_clips": 2}
            for label in labels
        },
        "updated_at": 1,
        "unvalidated_classes": [],
    }


def _wait_for_training(client):
    deadline = monotonic() + 3
    while monotonic() < deadline:
        status = client.get("/api/v1/custom/status").json()
        if status["status"] != "running":
            return status
        sleep(0.01)
    raise AssertionError("Training did not finish")


def test_custom_signs_listing_and_status(client):
    response = client.get("/api/v1/custom/signs")
    assert response.status_code == 200
    assert response.json()["signs"] == []
    assert response.json()["manifest"] == {}
    assert client.get("/api/v1/custom/status").json()["status"] == "idle"


def test_custom_sign_empty_record_validation(client):
    response = client.post("/api/v1/custom/record", data={"sign_name": ""}, files=VIDEO)
    assert response.status_code == 422


def test_training_requires_recordings_in_separate_sessions(client, store):
    assert client.post("/api/v1/custom/train").status_code == 400
    _recordings(store, "hair", sessions=("first",))
    response = client.post("/api/v1/custom/train")
    assert response.status_code == 422
    listing = client.get("/api/v1/custom/signs").json()
    assert listing["samples_per_session"] == 2
    assert listing["signs"][0]["training_ready"] is False
    assert listing["signs"][0]["session_samples"] == {"first": 2}


def test_recording_endpoint_preserves_session_boundaries(client, store):
    landmarks = np.full((3, FEATURE_DIM), 0.5, dtype=np.float32)
    client.app.state.services = replace(
        client.app.state.services, extract_landmarks=lambda _: landmarks
    )
    first = str(uuid4())
    second = str(uuid4())
    for session in (first, second):
        for _ in range(2):
            response = client.post(
                "/api/v1/custom/record",
                files=VIDEO,
                data={"sign_name": "hair", "session_id": session},
            )
            assert response.status_code == 200
    recordings = store.snapshot().recordings["hair"]
    assert [recording.session for recording in recordings] == [first, first, second, second]
    sign = client.get("/api/v1/custom/signs").json()["signs"][0]
    assert sign["training_ready"] is True
    assert sign["session_samples"] == {first: 2, second: 2}
    assert (
        client.post("/api/v1/custom/record", files=VIDEO, data={"sign_name": "book"}).status_code
        == 409
    )


def test_stale_legacy_model_does_not_take_over_asl(client, store):
    store.artifact.parent.mkdir()
    (store.artifact.parent / "custom_model.pt").write_bytes(b"stale weights")
    write_json(store.artifact.parent / "custom_manifest.json", {"custom_classes": ["hair"]})

    assert client.get("/api/v1/health").json()["custom_model_active"] is False
    assert client.get("/api/v1/custom/signs").json()["manifest"] == {}
    response = client.post("/api/v1/predict", files=VIDEO)
    assert response.json()["top1"]["gloss"] == "book"
    assert client.post("/api/v1/predict", data={"custom": True}, files=VIDEO).status_code == 409


def test_custom_recognition_is_explicit_and_deletion_survives_restart(client, store):
    _recordings(store, "hair")
    old_artifact = _artifact(store, store.snapshot())
    assert store.publish(old_artifact)
    assert client.get("/api/v1/health").json()["custom_model_active"] is True
    assert client.post("/api/v1/predict", files=VIDEO).json()["top1"]["gloss"] == "book"
    custom = client.post("/api/v1/predict", data={"custom": True}, files=VIDEO).json()
    assert custom["top1"]["gloss"] == "hair"
    assert custom["recognition_mode"] == "custom"
    assert client.get("/api/v1/learn/reference/hair", params={"custom": True}).status_code == 200

    assert client.delete("/api/v1/custom/signs/hair").status_code == 200
    assert not store.artifact.exists()
    assert client.get("/api/v1/custom/signs").json()["signs"] == []
    assert client.get("/api/v1/learn/reference/hair", params={"custom": True}).status_code == 404
    assert client.post("/api/v1/predict", data={"custom": True}, files=VIDEO).status_code == 409
    assert "hair" not in [row["gloss"] for row in client.get("/api/v1/classes").json()["classes"]]
    assert client.post("/api/v1/predict", files=VIDEO).json()["top1"]["gloss"] == "book"

    restarted = CustomSignStore(store.data_dir, store.artifact, store.base_checkpoint)
    _recordings(restarted, "hair", prefix="new")
    assert not restarted.publish(old_artifact)
    write_json(restarted.artifact, old_artifact)
    assert restarted.active() is None


def test_deleting_during_training_rebuilds_only_remaining_signs(client, store, monkeypatch):
    _recordings(store, "hair")
    _recordings(store, "custom_greeting")
    assert store.publish(_artifact(store, store.snapshot()))
    started = Event()
    proceed = Event()
    replacement_started = Event()
    replacement_proceed = Event()
    revisions = []

    def train(store, snapshot, _progress):
        revisions.append(snapshot.revision)
        if "hair" in snapshot.recordings:
            started.set()
            assert proceed.wait(3)
        else:
            replacement_started.set()
            assert replacement_proceed.wait(3)
        return _artifact(store, snapshot)

    monkeypatch.setattr(client.app.state.services.custom_signs, "train_model", train)
    assert client.post("/api/v1/custom/train").json()["status"] == "started"
    assert started.wait(3)
    try:
        assert client.delete("/api/v1/custom/signs/hair").status_code == 200
        assert client.get("/api/v1/health").json()["custom_model_active"] is False
        proceed.set()
        assert replacement_started.wait(3)
        assert store.active() is None
        replacement_proceed.set()
        assert _wait_for_training(client)["custom_classes"] == ["custom_greeting"]
        prediction = client.post("/api/v1/predict", files=VIDEO, data={"custom": True}).json()
        assert [candidate["gloss"] for candidate in prediction["top5"]] == ["custom_greeting"]
        assert len(set(revisions)) == 2
    finally:
        proceed.set()
        replacement_proceed.set()


def test_prediction_in_progress_rechecks_deletion(client, store, monkeypatch):
    _recordings(store, "hair")
    assert store.publish(_artifact(store, store.snapshot()))
    encoding_started = Event()
    proceed = Event()

    def embedding(_):
        encoding_started.set()
        assert proceed.wait(3)
        return np.array([1.0, 0.0])

    monkeypatch.setattr(
        client.app.state.services.predictor.landmark_predictor, "embedding", embedding
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        response = pool.submit(client.post, "/api/v1/predict", files=VIDEO, data={"custom": True})
        try:
            assert encoding_started.wait(3)
            assert client.delete("/api/v1/custom/signs/hair").status_code == 200
        finally:
            proceed.set()
        assert response.result(timeout=3).status_code == 409


def test_custom_head_accepts_held_out_sign_and_rejects_negative():
    positives = np.array([[1.0, 0.0], [0.98, 0.2]])
    held_out = np.array([[0.995, 0.1], [1.0, 0.0]])
    negatives = np.array([[0.0, 1.0], [-0.8, 0.6]])
    validation_negatives = np.array([[0.2, 0.98], [-1.0, 0.0]])
    head = _fit_head(positives, held_out, negatives, validation_negatives)
    assert head is not None
    artifact = {"heads": {"hair": head}}
    assert score_custom_heads(artifact, held_out[0])[0]["gloss"] == "hair"
    assert score_custom_heads(artifact, validation_negatives[0]) == []
    assert score_custom_heads(artifact, None) == []
    assert _fit_head(positives, held_out, negatives, held_out) is None
