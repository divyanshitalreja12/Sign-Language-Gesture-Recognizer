"""Tests for the interactive learning path, curriculum, and authentication."""
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.auth import create_access_token, decode_access_token, hash_password, verify_password
from backend.database import get_user_progress, record_sign_progress
from ml.curriculum import get_curriculum, resolve_reference_video


client = TestClient(app)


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


def test_auth_api_flow():
    import uuid
    uname = f"u_{uuid.uuid4().hex[:8]}"
    email = f"{uname}@example.com"
    pwd = "password123"

    # Register
    reg_res = client.post("/api/v1/auth/register", json={
        "username": uname,
        "email": email,
        "password": pwd,
    })
    assert reg_res.status_code == 200
    token = reg_res.json()["token"]

    # Login
    log_res = client.post("/api/v1/auth/login", json={
        "username_or_email": uname,
        "password": pwd,
    })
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


# [Milestone 30/30: architecture refinement]
