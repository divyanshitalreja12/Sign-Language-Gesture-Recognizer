"""Recording, deletion, and custom training routes."""

from fastapi import APIRouter, File, Form, UploadFile

from ..custom_signs import RecordingUpload
from ..services import Services

router = APIRouter()


@router.get("/api/v1/custom/signs")
def get_custom_signs(services: Services):
    return services.custom_signs.list_signs()


@router.post("/api/v1/custom/record")
def record_custom_sign(
    services: Services,
    sign_name: str = Form(...),
    video: UploadFile = File(...),
    session_id: str | None = Form(None),
):
    upload = RecordingUpload(sign_name, video.file, video.filename, session_id)
    return services.custom_signs.record(upload, services.extract_landmarks)


@router.delete("/api/v1/custom/signs/{sign_name}")
def delete_custom_sign(sign_name: str, services: Services):
    return services.custom_signs.delete(sign_name)


@router.post("/api/v1/custom/train")
def train_custom(services: Services):
    return services.custom_signs.train()


@router.get("/api/v1/custom/status")
def get_custom_train_status(services: Services):
    return services.custom_signs.status()
