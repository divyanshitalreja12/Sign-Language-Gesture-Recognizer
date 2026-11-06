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


# [Milestone 5/30: architecture refinement]
