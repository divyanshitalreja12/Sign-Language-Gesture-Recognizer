"""FastAPI routes for the local WLASL-100 & Custom Sign website."""
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
import uuid

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, EmailStr

from .auth import (
    create_access_token,
    get_current_user,
    get_optional_current_user,
    hash_password,
    verify_password,
)
from .database import (
    create_user,
    get_user_by_username_or_email,
    get_user_progress,
    record_sign_progress,
)
from .predictor import ModelArtifactError, Predictor
from .state import LABELS_PATH, MODEL_ROOT, PREVIEW_MODEL_ROOT, optional_json, public_metrics, training_state
from ml.curriculum import get_curriculum, resolve_reference_video
from ml.custom_train import (
    CUSTOM_CHECKPOINT,
    CUSTOM_DATA_DIR,
    CUSTOM_MANIFEST,
    scan_custom_dataset,
    train_custom_model,
)
from ml.landmarks import extract_video_landmarks
from ml.learn_eval import evaluate_sign_attempt

MAX_VIDEO_BYTES = 50 * 1024 * 1024
ALLOWED_TYPES = {"video/mp4", "video/webm", "video/quicktime", "video/x-msvideo", "application/octet-stream"}
predictor = Predictor(MODEL_ROOT, PREVIEW_MODEL_ROOT)

app = FastAPI(
    title="SignScope ASL Recognition API",
    version="0.2.0",
    description="Local inference for WLASL-100 & Custom Signs with MediaPipe Keypoints & CNN-LSTM.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Custom sign training state
custom_lock = threading.Lock()
custom_train_state = {
    "status": "idle",
    "epoch": 0,
    "max_epochs": 0,
    "train_loss": 0.0,
    "val_top1": 0.0,
    "error": None,
    "updated_at": 0,
}


@app.get("/api/v1/health")
def health():
    state = training_state()
    model_error = None
    try:


# [Milestone 3/20: architecture refinement]
