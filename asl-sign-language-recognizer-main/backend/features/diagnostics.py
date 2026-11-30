"""Public model and experiment diagnostics."""

from fastapi import APIRouter, HTTPException

from ..predictor import ModelArtifactError
from ..services import Services
from ..state import LABELS_PATH, optional_json, public_metrics, training_state

router = APIRouter()


@router.get("/api/v1/health")
def health(services: Services):
    predictor = services.predictor
    custom_store = services.custom_signs.store
    state = training_state()
    model_error = None
    try:
        metadata = predictor.metadata()
    except ModelArtifactError as exc:
        metadata = None
        model_error = str(exc)

    with custom_store.lock:
        snapshot = custom_store.snapshot()
        custom_active = custom_store.active(snapshot) is not None
        custom_signs = list(snapshot.recordings)

    return {
        "status": "ready" if (metadata or predictor.available()) else "training",
        "model_loaded": predictor.available(),
        "model_version": metadata.get("model_version") if metadata else "mediapipe_landmark_v2",
        "model_status": metadata.get("release_status") if metadata else "landmark_ready",
        "evaluation_scope": metadata.get("evaluation_scope")
        if metadata
        else "MediaPipe Spatial-Temporal Landmark Model",
        "validation_metrics": metadata.get("validation_metrics") if metadata else None,
        "model_error": model_error,
        "num_classes": len(optional_json(LABELS_PATH) or []),
        "custom_signs_count": len(custom_signs),
        "custom_model_active": custom_active,
        "custom_model_revision": snapshot.revision if custom_active else None,
        "training": state,
    }


@router.get("/api/v1/classes")
def classes(services: Services):
    base_labels = list(optional_json(LABELS_PATH) or [])
    artifact = services.custom_signs.store.active()
    custom_signs = list(artifact["heads"]) if artifact else []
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


@router.get("/api/v1/metrics")
def metrics():
    return public_metrics()


@router.get("/api/v1/training")
def training():
    return training_state()
