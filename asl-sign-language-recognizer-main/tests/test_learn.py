"""Tests for the interactive learning path, curriculum, and authentication."""
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.app import app


# [Milestone 2/30: architecture refinement]
