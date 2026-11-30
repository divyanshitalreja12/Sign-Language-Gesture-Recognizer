from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.predictor import ModelArtifactError

app = create_app()
client = TestClient(app)
predictor = app.state.services.predictor


def test_public_status_and_vocabulary_are_available():
    health = client.get("/api/v1/health")
    classes = client.get("/api/v1/classes")
    metrics = client.get("/api/v1/metrics")

    assert health.status_code == 200
    assert health.json()["num_classes"] == 100
    assert classes.status_code == 200
    assert classes.json()["count"] == 100
    assert classes.json()["classes"][0] == {"id": 0, "gloss": "book"}
    assert metrics.status_code == 200
    assert metrics.json()["targets"]["top1"] == 0.30


def test_prediction_returns_503_before_model_export(monkeypatch):
    monkeypatch.setattr(predictor, "available", lambda: False)
    response = client.post(
        "/api/v1/predict",
        files={"video": ("clip.webm", b"video", "video/webm")},
    )
    assert response.status_code == 503
    assert "not exported" in response.json()["detail"]


def test_prediction_validates_media_type(monkeypatch):
    monkeypatch.setattr(predictor, "available", lambda: True)
    response = client.post(
        "/api/v1/predict",
        files={"video": ("clip.txt", b"text", "text/plain")},
    )
    assert response.status_code == 415


def test_uploaded_video_is_removed_after_prediction(monkeypatch):
    temporary_path = None

    def fake_predict(path: Path):
        nonlocal temporary_path
        temporary_path = path
        assert path.is_file()
        return {
            "rejected": False,
            "threshold": 0.4,
            "top1": {"gloss": "book", "score": 0.8},
            "top5": [{"gloss": "book", "score": 0.8}],
            "latency_ms": 1.0,
            "model_version": "test",
        }

    monkeypatch.setattr(predictor, "available", lambda: True)
    monkeypatch.setattr(predictor, "predict", fake_predict)
    response = client.post(
        "/api/v1/predict",
        files={"video": ("clip.webm", b"video bytes", "video/webm")},
    )

    assert response.status_code == 200
    assert response.json()["top1"]["gloss"] == "book"
    assert temporary_path is not None
    assert not temporary_path.exists()


def test_incompatible_model_artifact_returns_503(monkeypatch):
    monkeypatch.setattr(predictor, "available", lambda: True)
    monkeypatch.setattr(
        predictor,
        "predict",
        lambda _path: (_ for _ in ()).throw(ModelArtifactError("checksum mismatch")),
    )
    response = client.post(
        "/api/v1/predict",
        files={"video": ("clip.webm", b"video bytes", "video/webm")},
    )
    assert response.status_code == 503
    assert "checksum mismatch" in response.json()["detail"]
