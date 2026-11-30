"""Video upload and sign recognition routes."""

import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..predictor import CustomModelUnavailable, ModelArtifactError
from ..services import Services
from ..uploads import copy_bounded_video, video_suffix

ALLOWED_TYPES = {
    "video/mp4",
    "video/webm",
    "video/quicktime",
    "video/x-msvideo",
    "application/octet-stream",
}


router = APIRouter()


@router.post("/api/v1/predict")
def predict(services: Services, video: UploadFile = File(...), custom: bool = Form(False)):
    predictor = services.predictor
    if not predictor.available():
        raise HTTPException(
            503,
            "The evaluated model is not exported yet. Training and validation are still in progress.",
        )
    if video.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "Upload an MP4, WebM, MOV, or AVI video")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=video_suffix(video.filename), delete=False
        ) as output:
            temporary = Path(output.name)
            size = copy_bounded_video(video.file, output, "Video exceeds the 50 MB upload limit")
        if size == 0:
            raise HTTPException(422, "The uploaded video is empty")
        try:
            return predictor.predict_custom(temporary) if custom else predictor.predict(temporary)
        except CustomModelUnavailable as exc:
            raise HTTPException(409, str(exc)) from exc
        except ModelArtifactError as exc:
            raise HTTPException(
                503, f"The model artifact is incompatible or damaged: {exc}"
            ) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, f"Video could not be processed: {exc}") from exc
    finally:
        video.file.close()
        if temporary:
            temporary.unlink(missing_ok=True)
