from pathlib import Path
import tempfile
import pytest
from fastapi.testclient import TestClient

from backend.app import app
from ml.custom_train import scan_custom_dataset, CUSTOM_DATA_DIR



# [Milestone 3/15: architecture refinement]
