"""Tests for the interactive learning path, curriculum, and authentication."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.auth import create_access_token, decode_access_token, hash_password, verify_password
from backend.database import record_sign_progress
from backend.services import default_services
from ml.curriculum import RECORDS_PATH, build_curriculum, get_curriculum, resolve_reference_video
from ml.landmark_predict import LandmarkPredictor
from ml.landmarks import NUM_HAND_LANDMARKS, TOTAL_LANDMARKS

client = TestClient(create_app())


def test_auth_password_hashing():
    pwd = "securepassword123"
    h, salt = hash_password(pwd)
    assert verify_password(pwd, h, salt) is True
    assert verify_password("wrongpassword", h, salt) is False


def test_jwt_token_creation_and_verification():
    token = create_access_token(user_id=42, username="sign_learner")
    payload = decode_access_token(token)
    assert payload is not None
    assert payload["sub"] == "42"
    assert payload["username"] == "sign_learner"

    # Corrupt token
    assert decode_access_token(token + "corrupt") is None


def test_curriculum_integrity():
    curr = get_curriculum(include_custom=True)
    assert curr["total_levels"] >= 6
    assert curr["total_words"] >= 100

    # Ensure Level 1 has common words
    level1 = curr["levels"][0]
    words = [w["gloss"] for w in level1["words"]]
    assert "yes" in words or "no" in words or "help" in words


def test_reference_video_resolver():
    # Standard WLASL sign
    book_vid = resolve_reference_video("book")
    assert book_vid is not None
    assert book_vid.exists()

    # Streaming API
    res = client.get("/api/v1/learn/reference/book")
    assert res.status_code == 200
    assert res.headers["content-type"] in ("video/mp4", "video/webm")


def test_bundled_lesson_videos_match_curriculum_and_wlasl():
    cached = get_curriculum(include_custom=False)
    rebuilt = build_curriculum(save=False)
    records = {row["video_id"]: row["gloss"] for row in json.loads(RECORDS_PATH.read_text())}

    assert cached == rebuilt
    for level in cached["levels"]:
        for lesson in level["words"]:
            gloss, clip_id = lesson["gloss"], lesson["video_id"]
            assert records[clip_id] == gloss
            assert lesson["video_url"] == f"/api/v1/learn/reference/{gloss}?clip={clip_id}"
            assert resolve_reference_video(gloss).is_file()


def test_auth_api_flow():
    import uuid

    uname = f"u_{uuid.uuid4().hex[:8]}"
    email = f"{uname}@example.com"
    pwd = "password123"

    # Register
    reg_res = client.post(
        "/api/v1/auth/register",
        json={
            "username": uname,
            "email": email,
            "password": pwd,
        },
    )
    assert reg_res.status_code == 200
    token = reg_res.json()["token"]

    # Login
    log_res = client.post(
        "/api/v1/auth/login",
        json={
            "username_or_email": uname,
            "password": pwd,
        },
    )
    assert log_res.status_code == 200

    # Auth Me
    me_res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_res.status_code == 200
    assert me_res.json()["user"]["username"] == uname


def test_learning_progress_recording():
    import uuid

    uname = f"u_{uuid.uuid4().hex[:8]}"
    pwd_h, salt = hash_password("pass123")
    from backend.database import create_user

    u = create_user(uname, f"{uname}@example.com", pwd_h, salt)
    uid = u["id"]

    prog = record_sign_progress(uid, "book", passed=True, score=0.92, xp_gain=15)
    assert prog["mastered_count"] == 1
    assert prog["signs"]["book"]["status"] == "mastered"
    assert prog["signs"]["book"]["best_score"] == 0.92


def test_evaluate_sign_attempt_feedback():
    import numpy as np

    from ml.learn_eval import evaluate_sign_attempt

    dummy_coords = np.zeros((30, 49 * 3), dtype=np.float32)

    # Simulate a failed attempt where user tried 'what' but model saw 'table'
    pred_res = {
        "top1": {"gloss": "table", "score": 0.82},
        "top5": [
            {"gloss": "table", "score": 0.82},
            {"gloss": "chair", "score": 0.10},
        ],
        "rejected": False,
    }

    eval_res = evaluate_sign_attempt(
        prediction_result=pred_res,
        target_gloss="what",
        video_path=Path("dummy.webm"),
        precomputed_coords=dummy_coords,
    )

    assert eval_res["passed"] is False
    assert len(eval_res["feedback"]) > 0
    # Must specifically mention the gesture mismatch
    assert any("Gesture Mismatch" in tip for tip in eval_res["feedback"])
    assert any("table" in tip for tip in eval_res["feedback"])
    # Must mention correct technique
    assert any("Correct Technique" in tip for tip in eval_res["feedback"])


def test_evaluation_reuses_extraction_and_counts_the_detected_hand(monkeypatch):
    frames = np.zeros((3, TOTAL_LANDMARKS, 3), dtype=np.float32)
    frames[:, :NUM_HAND_LANDMARKS, 1] = -0.2
    frames[:, 2 * NUM_HAND_LANDMARKS + 1 : 2 * NUM_HAND_LANDMARKS + 3, 0] = 0.5
    files = []

    def extract(video_path):
        assert video_path.read_bytes() == b"video"
        files.append(video_path)
        return frames.reshape(3, -1)

    def predict(video_path, *, get_landmarks):
        assert get_landmarks().shape == (3, TOTAL_LANDMARKS * 3)
        book = {"gloss": "book", "score": 0.9}
        return {"rejected": False, "top1": book, "top5": [book]}

    services = replace(default_services(), extract_landmarks=extract)
    monkeypatch.setattr(services.predictor, "predict", predict)
    client = TestClient(create_app(services))
    response = client.post(
        "/api/v1/learn/evaluate",
        data={"target_gloss": "book"},
        files={"video": ("book.mp4", b"video", "video/mp4")},
    )
    assert response.status_code == 200
    evaluation = response.json()["evaluation"]
    assert evaluation["passed"]
    assert evaluation["kinematics"]["active_hand_count"] == 1
    assert len(files) == 1
    assert not files[0].exists()


def test_landmark_prediction_rejects_video_without_hands():
    predictor = LandmarkPredictor(device="cpu")
    frames = np.zeros((3, TOTAL_LANDMARKS, 3), dtype=np.float32)
    frames[:, 2 * NUM_HAND_LANDMARKS :, 1] = 0.5

    result = predictor.predict_video(
        Path("no-sign.mp4"),
        get_landmarks=lambda: frames.reshape(3, -1),
    )
    assert result["rejected"]
    assert result["top1"] is None
    assert result["top5"] == []
