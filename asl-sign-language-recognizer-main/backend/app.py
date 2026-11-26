"""FastAPI routes for the local WLASL-100 & Custom Sign website."""
from functools import cache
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
    active_custom_model_file,
    scan_custom_dataset,
    train_custom_model,
)
from ml.landmarks import extract_inference_landmarks, extract_video_landmarks, temporal_resample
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
        metadata = predictor.metadata()
    except ModelArtifactError as exc:
        metadata = None
        model_error = str(exc)

    custom_active = active_custom_model_file(CUSTOM_CHECKPOINT).is_file()
    custom_signs = list(scan_custom_dataset().keys())

    return {
        "status": "ready" if (metadata or predictor.available()) else "training",
        "model_loaded": predictor.available(),
        "model_version": metadata.get("model_version") if metadata else ("custom_sign_v2" if custom_active else "mediapipe_landmark_v2"),
        "model_status": metadata.get("release_status") if metadata else ("custom_accelerated" if custom_active else "landmark_ready"),
        "evaluation_scope": metadata.get("evaluation_scope") if metadata else "MediaPipe Spatial-Temporal Landmark Model",
        "validation_metrics": metadata.get("validation_metrics") if metadata else None,
        "model_error": model_error,
        "num_classes": len(optional_json(LABELS_PATH) or []),
        "custom_signs_count": len(custom_signs),
        "custom_model_active": custom_active,
        "training": state,
    }


@app.get("/api/v1/classes")
def classes():
    base_labels = list(optional_json(LABELS_PATH) or [])
    custom_signs = list(scan_custom_dataset().keys())
    all_labels = list(base_labels)
    for cs in sorted(custom_signs):
        if cs not in all_labels:
            all_labels.append(cs)

    if not base_labels:
        raise HTTPException(503, "Class vocabulary is unavailable")

    class_list = []
    for index, gloss in enumerate(all_labels):
        item = {"id": index, "gloss": gloss}
        if gloss in custom_signs:
            item["is_custom"] = True
        class_list.append(item)

    return {
        "count": len(base_labels),
        "total_count": len(all_labels),
        "custom_count": len(custom_signs),
        "classes": class_list,
    }


@app.get("/api/v1/metrics")
def metrics():
    return public_metrics()


@app.get("/api/v1/training")
def training():
    return training_state()


@app.post("/api/v1/predict")
def predict(video: UploadFile = File(...)):
    if not predictor.available():
        raise HTTPException(
            503,
            "The evaluated model is not exported yet. Training and validation are still in progress.",
        )
    if video.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "Upload an MP4, WebM, MOV, or AVI video")
    suffix = Path(video.filename or "clip.webm").suffix.lower()
    if suffix not in {".mp4", ".webm", ".mov", ".avi"}:
        suffix = ".webm"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as output:
            temporary = Path(output.name)
            size = 0
            while chunk := video.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, "Video exceeds the 50 MB upload limit")
                output.write(chunk)
        if size == 0:
            raise HTTPException(422, "The uploaded video is empty")
        try:
            return predictor.predict(temporary)
        except ModelArtifactError as exc:
            raise HTTPException(503, f"The model artifact is incompatible or damaged: {exc}") from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, f"Video could not be processed: {exc}") from exc
    finally:
        video.file.close()
        if temporary:
            temporary.unlink(missing_ok=True)


# ==========================================
# CUSTOM SIGN ENDPOINTS
# ==========================================

@app.get("/api/v1/custom/signs")
def get_custom_signs():
    """List all user-recorded custom signs and sample counts."""
    signs_map = scan_custom_dataset()
    custom_manifest = {}
    manifest_path = active_custom_model_file(CUSTOM_MANIFEST)
    if manifest_path.is_file():
        try:
            with open(manifest_path) as f:
                custom_manifest = json.load(f)
        except Exception:
            pass

    items = []
    for sign_name, clips in sorted(signs_map.items()):
        items.append({
            "name": sign_name,
            "sample_count": len(clips),
            "clips": [p.name for p in clips],
        })

    return {
        "count": len(items),
        "signs": items,
        "model_trained": active_custom_model_file(CUSTOM_CHECKPOINT).is_file(),
        "manifest": custom_manifest,
        "training_state": custom_train_state,
    }


@app.post("/api/v1/custom/record")
def record_custom_sign(
    sign_name: str = Form(...),
    video: UploadFile = File(...)
):
    """Save an isolated custom sign recording and immediately extract normalized landmarks."""
    clean_name = re.sub(r"[^a-zA-Z0-9_\- ]", "", sign_name).strip().lower().replace(" ", "_")
    if not clean_name:
        raise HTTPException(422, "Invalid sign name. Use letters, numbers, and hyphens/underscores.")

    sign_dir = CUSTOM_DATA_DIR / clean_name
    sign_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(video.filename or "clip.webm").suffix.lower()
    if suffix not in {".mp4", ".webm", ".mov", ".avi"}:
        suffix = ".webm"

    clip_id = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
    video_dest = sign_dir / f"{clip_id}{suffix}"

    try:
        with open(video_dest, "wb") as f:
            size = 0
            while chunk := video.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, "Video exceeds the 50 MB limit")
                f.write(chunk)
        if size == 0:
            raise HTTPException(422, "Uploaded video was empty")

        # Extract MediaPipe landmarks with CLAHE lighting normalization
        npy_dest = sign_dir / f"{clip_id}.npy"
        coords = extract_video_landmarks(video_dest, target_frames=45)
        np.save(npy_dest, coords)

    except Exception as exc:
        video_dest.unlink(missing_ok=True)
        npy_dest.unlink(missing_ok=True)
        raise HTTPException(500, f"Failed to record custom sign: {exc}")
    finally:
        video.file.close()

    total_samples = len(list(sign_dir.glob("*.npy")))
    return {
        "status": "saved",
        "sign_name": clean_name,
        "clip_id": clip_id,
        "total_samples": total_samples,
        "message": f"Recorded '{clean_name}'. Total clips for this sign: {total_samples}",
    }


@app.delete("/api/v1/custom/signs/{sign_name}")
def delete_custom_sign(sign_name: str):
    """Delete a custom sign and its recorded clips."""
    clean_name = re.sub(r"[^a-zA-Z0-9_\- ]", "", sign_name).strip().lower().replace(" ", "_")
    if not clean_name:
        raise HTTPException(400, "Invalid sign name")
    sign_dir = CUSTOM_DATA_DIR / clean_name
    if not sign_dir.exists():
        raise HTTPException(404, f"Custom sign '{clean_name}' does not exist")

    shutil.rmtree(sign_dir, ignore_errors=True)
    return {"status": "deleted", "sign_name": clean_name}


@app.post("/api/v1/custom/train")
def train_custom():
    """Trigger background fine-tuning of custom signs into the landmark model."""
    signs = scan_custom_dataset()
    if not signs:
        raise HTTPException(400, "No custom signs to train. Record at least one custom sign first.")

    with custom_lock:
        if custom_train_state["status"] == "running":
            return {"status": "already_running", "message": "Training is already in progress"}
        custom_train_state["status"] = "running"
        custom_train_state["phase"] = "starting"
        custom_train_state["message"] = "Initializing training pipeline..."
        custom_train_state["epoch"] = 0
        custom_train_state["max_epochs"] = 35
        custom_train_state["train_loss"] = 0.0
        custom_train_state["val_top1"] = 0.0
        custom_train_state["error"] = None
        custom_train_state["updated_at"] = time.time()

    def run_job():
        try:
            def on_progress(phase, details):
                with custom_lock:
                    custom_train_state["phase"] = phase
                    custom_train_state["message"] = details.get("message", "")
                    if "epoch" in details:
                        custom_train_state["epoch"] = details["epoch"]
                        custom_train_state["max_epochs"] = details["max_epochs"]
                        custom_train_state["train_loss"] = float(details.get("train_loss", 0.0))
                        custom_train_state["val_top1"] = float(details.get("val_top1", 0.0))
                    custom_train_state["updated_at"] = time.time()

            result = train_custom_model(epochs=35, progress_callback=on_progress)
            with custom_lock:
                custom_train_state["status"] = "complete"
                custom_train_state["phase"] = "complete"
                custom_train_state["message"] = f"Custom model ready! Trained {len(result.get('custom_classes', []))} sign(s)."
                custom_train_state["custom_classes"] = result.get("custom_classes", [])
                custom_train_state["updated_at"] = time.time()
                # Reload predictor immediately
                predictor.custom_predictor = None
        except Exception as exc:
            with custom_lock:
                custom_train_state["status"] = "failed"
                custom_train_state["phase"] = "failed"
                custom_train_state["error"] = str(exc)
                custom_train_state["message"] = f"Training failed: {exc}"
                custom_train_state["updated_at"] = time.time()

    thread = threading.Thread(target=run_job, daemon=True)
    thread.start()

    return {
        "status": "started",
        "signs_to_train": list(signs.keys()),
        "message": f"Started training model on {len(signs)} custom signs.",
    }


@app.get("/api/v1/custom/status")
def get_custom_train_status():
    """Get status of custom model training."""
    with custom_lock:
        return dict(custom_train_state)


# ==========================================
# AUTHENTICATION ROUTES
# ==========================================
class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str


class LoginRequest(BaseModel):
    username_or_email: str
    password: str


@app.post("/api/v1/auth/register")
def register(req: RegisterRequest):
    """Register a new user account."""
    username = req.username.strip().lower()
    email = req.email.strip().lower()
    if len(username) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters")
    if "@" not in email or "." not in email:
        raise HTTPException(status_code=400, detail="Invalid email address")
    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")

    existing = get_user_by_username_or_email(username) or get_user_by_username_or_email(email)
    if existing:
        raise HTTPException(status_code=409, detail="A user with that username or email already exists")

    pwd_hash, salt = hash_password(req.password)
    user = create_user(username, email, pwd_hash, salt)
    token = create_access_token(user["id"], user["username"])

    return {
        "status": "success",
        "token": token,
        "user": user,
    }


@app.post("/api/v1/auth/login")
def login(req: LoginRequest):
    """Authenticate existing user and return JWT bearer token."""
    user = get_user_by_username_or_email(req.username_or_email)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    if not verify_password(req.password, user["password_hash"], user["salt"]):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_access_token(user["id"], user["username"])
    # Do not leak hash/salt
    safe_user = {k: v for k, v in user.items() if k not in ("password_hash", "salt")}
    return {
        "status": "success",
        "token": token,
        "user": safe_user,
    }


@app.get("/api/v1/auth/me")
def get_current_user_profile(user: dict = Depends(get_optional_current_user)):
    """Get current user account profile and metrics."""
    return {"user": user}


# ==========================================
# INTERACTIVE LEARNING PATH ROUTES
# ==========================================
@app.get("/api/v1/learn/curriculum")
def get_learning_curriculum(include_custom: bool = True):
    """Return the structured learning curriculum with all levels, hints, and custom signs."""
    return get_curriculum(include_custom=include_custom)


@app.get("/api/v1/learn/reference/{gloss}")
def stream_reference_video(gloss: str, custom: bool = False):
    """Stream reference video demonstration for standard WLASL or custom signs."""
    video_path = resolve_reference_video(gloss, is_custom=custom)
    if not video_path or not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Reference video for '{gloss}' not found")

    media_type = "video/mp4" if video_path.suffix.lower() == ".mp4" else "video/webm"
    return FileResponse(
        video_path,
        media_type=media_type,
        headers={
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.post("/api/v1/learn/evaluate")
def evaluate_learning_attempt(
    target_gloss: str = Form(...),
    is_custom: bool = Form(False),
    video: UploadFile = File(...),
    user: dict = Depends(get_optional_current_user),
):
    """Evaluate a user's sign attempt against target gloss and provide kinematic feedback."""
    if not predictor.available():
        raise HTTPException(status_code=503, detail="Inference engine is currently unavailable")

    raw = video.file.read(MAX_VIDEO_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty video upload")
    if len(raw) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Video exceeds 50MB limit")

    ext = Path(video.filename or "attempt.webm").suffix.lower()
    if ext not in (".webm", ".mp4", ".mov", ".avi"):
        ext = ".webm"

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(raw)
        temp_path = Path(tmp.name)

    try:
        @cache
        def get_landmarks():
            return extract_inference_landmarks(temp_path)

        try:
            pred_res = predictor.predict(temp_path, get_landmarks=get_landmarks)
        except ModelArtifactError as exc:
            raise HTTPException(503, f"The model artifact is incompatible or damaged: {exc}") from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, f"Video could not be processed: {exc}") from exc

        eval_res = evaluate_sign_attempt(
            prediction_result=pred_res,
            target_gloss=target_gloss,
            video_path=temp_path,
            is_custom=is_custom,
            get_landmarks=get_landmarks,
        )

        # Record progress in database if user is authenticated
        user_id = user.get("id", 0)
        progress_summary = None
        if user_id > 0:
            progress_summary = record_sign_progress(
                user_id=user_id,
                gloss=target_gloss,
                passed=eval_res["passed"],
                score=float(eval_res["confidence"]),
                is_custom=is_custom,
                xp_gain=eval_res["xp_earned"],
            )

        return {
            "status": "success",
            "evaluation": eval_res,
            "prediction": pred_res,
            "user_progress": progress_summary,
        }
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


@app.get("/api/v1/learn/progress")
def get_user_learning_progress(user: dict = Depends(get_optional_current_user)):
    """Return learning progress, mastered count, and XP for current user."""
    user_id = user.get("id", 0)
    if user_id == 0:
        return {
            "user_id": 0,
            "xp": 0,
            "streak": 1,
            "mastered_count": 0,
            "learning_count": 0,
            "total_practiced": 0,
            "signs": {},
            "is_guest": True,
        }
    return get_user_progress(user_id)


# ==========================================
# STATIC FRONTEND SERVING
# ==========================================
frontend_dist = Path("frontend/dist")
if frontend_dist.is_dir():
    frontend_dist = frontend_dist.resolve()
    app.mount("/assets", StaticFiles(directory=frontend_dist / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target = (frontend_dist / full_path).resolve()
        if not target.is_relative_to(frontend_dist):
            raise HTTPException(status_code=404, detail="Page not found")
        if target.is_file():
            return FileResponse(target)
        return FileResponse(frontend_dist / "index.html")
