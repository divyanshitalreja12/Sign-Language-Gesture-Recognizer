"""FastAPI routes for the local WLASL-100 website."""
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .predictor import ModelArtifactError, Predictor
from .state import LABELS_PATH, MODEL_ROOT, PREVIEW_MODEL_ROOT, optional_json, public_metrics, training_state

MAX_VIDEO_BYTES = 50 * 1024 * 1024
ALLOWED_TYPES = {"video/mp4", "video/webm", "video/quicktime", "video/x-msvideo", "application/octet-stream"}
predictor = Predictor(MODEL_ROOT, PREVIEW_MODEL_ROOT)

app = FastAPI(
    title="SignScope ASL Recognition API",
    version="0.1.0",
    description="Local inference for the evaluated WLASL-100 MobileNetV2-LSTM model.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5134", "http://127.0.0.1:5134"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
def health():
    state = training_state()
    model_error = None
    try:
        metadata = predictor.metadata()
    except ModelArtifactError as exc:
        metadata = None
        model_error = str(exc)
    return {
        "status": "ready" if metadata else "model_error" if model_error else "training",
        "model_loaded": metadata is not None,
        "model_version": metadata.get("model_version") if metadata else None,
        "model_status": metadata.get("release_status") if metadata else None,
        "evaluation_scope": metadata.get("evaluation_scope") if metadata else None,
        "validation_metrics": metadata.get("validation_metrics") if metadata else None,
        "model_error": model_error,
        "num_classes": len(optional_json(LABELS_PATH) or []),
        "training": state,
    }


@app.get("/api/v1/classes")
def classes():
    labels = optional_json(LABELS_PATH)
    if not labels:
        raise HTTPException(503, "Class vocabulary is unavailable")
    return {"count": len(labels), "classes": [{"id": index, "gloss": gloss} for index, gloss in enumerate(labels)]}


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
