from pathlib import Path
import tempfile
import pytest
from fastapi.testclient import TestClient

from backend.app import app
from ml.custom_train import scan_custom_dataset, CUSTOM_DATA_DIR


client = TestClient(app)


def test_custom_signs_listing():
    res = client.get("/api/v1/custom/signs")
    assert res.status_code == 200
    data = res.json()
    assert "count" in data
    assert "signs" in data
    assert "training_state" in data


def test_custom_signs_status():
    res = client.get("/api/v1/custom/status")
    assert res.status_code == 200
    data = res.json()
    assert "status" in data


def test_custom_sign_empty_record_validation():
    res = client.post(
        "/api/v1/custom/record",
        data={"sign_name": ""},
        files={"video": ("empty.webm", b"", "video/webm")},
    )
    assert res.status_code == 422


def test_custom_sign_train_requires_signs(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.app.scan_custom_dataset", lambda: {})
    res = client.post("/api/v1/custom/train")
    assert res.status_code == 400



# [Milestone 15/15: architecture refinement]
