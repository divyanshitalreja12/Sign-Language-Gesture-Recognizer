"""Compatibility imports for evaluation and release commands."""

from .inference.artifacts import load_artifact, load_checkpoint
from .offline.evaluation import (
    benchmark,
    calibrate,
    collect,
    evaluate,
    evaluate_webcam,
    fit_temperature,
    predict,
    validate_webcam,
    validate_webcam_value,
    webcam_audit,
    webcam_logits,
)
from .offline.release import export_model, export_preview, freeze_release, test_release

__all__ = [
    "load_artifact",
    "load_checkpoint",
    "benchmark",
    "calibrate",
    "collect",
    "evaluate",
    "evaluate_webcam",
    "fit_temperature",
    "predict",
    "validate_webcam",
    "validate_webcam_value",
    "webcam_audit",
    "webcam_logits",
    "export_model",
    "export_preview",
    "freeze_release",
    "test_release",
]
