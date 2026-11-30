"""Learning curriculum, lesson media, and practice routes."""

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from ml.curriculum import get_curriculum, resolve_reference_video

from ..learning import LearningAttempt, score_attempt
from ..services import Services, get_optional_current_user
from ..uploads import MAX_VIDEO_BYTES, video_suffix

router = APIRouter()


@router.get("/api/v1/learn/curriculum")
def get_learning_curriculum(services: Services, include_custom: bool = True):
    """Return the structured learning curriculum with all levels, hints, and custom signs."""
    custom_store = services.custom_signs.store
    artifact = custom_store.active() if include_custom else None
    return get_curriculum(
        include_custom=artifact is not None,
        custom_labels=set(artifact["heads"]) if artifact else None,
        custom_data_dir=custom_store.data_dir,
    )


@router.get("/api/v1/learn/reference/{gloss}")
def stream_reference_video(gloss: str, services: Services, custom: bool = False):
    """Stream reference video demonstration for standard WLASL or custom signs."""
    custom_store = services.custom_signs.store
    with custom_store.lock:
        artifact = custom_store.active() if custom else None
        if custom and (artifact is None or gloss.strip().lower() not in artifact["heads"]):
            raise HTTPException(404, "This custom sign is no longer available.")
        video_path = resolve_reference_video(
            gloss, is_custom=custom, custom_data_dir=custom_store.data_dir
        )
    if not video_path or not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Reference video for '{gloss}' not found")

    media_type = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
    }.get(video_path.suffix.lower(), "video/webm")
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


@router.post("/api/v1/learn/evaluate")
def evaluate_learning_attempt(
    services: Services,
    target_gloss: str = Form(...),
    is_custom: bool = Form(False),
    video: UploadFile = File(...),
    user: dict = Depends(get_optional_current_user),
):
    """Evaluate a user's sign attempt against target gloss and provide kinematic feedback."""
    if not services.predictor.available():
        raise HTTPException(status_code=503, detail="Inference engine is currently unavailable")

    raw = video.file.read(MAX_VIDEO_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty video upload")
    if len(raw) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Video exceeds 50MB limit")

    with tempfile.NamedTemporaryFile(suffix=video_suffix(video.filename), delete=False) as tmp:
        tmp.write(raw)
        temp_path = Path(tmp.name)

    try:
        attempt = LearningAttempt(temp_path, target_gloss, is_custom, user.get("id", 0))
        return score_attempt(services, attempt)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


@router.get("/api/v1/learn/progress")
def get_user_learning_progress(services: Services, user: dict = Depends(get_optional_current_user)):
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
    return services.progress.get_user_progress(user_id)
