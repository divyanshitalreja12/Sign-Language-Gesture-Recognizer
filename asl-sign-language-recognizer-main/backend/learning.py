"""Learning attempt evaluation and progress orchestration."""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from ml.learn_eval import evaluate_sign_attempt

from .errors import ServiceError
from .predictor import CustomModelUnavailable, ModelArtifactError

if TYPE_CHECKING:
    from .services import AppServices


@dataclass(frozen=True)
class LearningAttempt:
    video: Path
    gloss: str
    is_custom: bool
    user_id: int


def score_attempt(services: "AppServices", attempt: LearningAttempt):
    @cache
    def get_landmarks():
        return services.extract_landmarks(attempt.video)

    try:
        if attempt.is_custom:
            pred_res = services.predictor.predict_custom(
                attempt.video,
                get_landmarks=get_landmarks,
                target=attempt.gloss.strip().lower(),
            )
        else:
            pred_res = services.predictor.predict(attempt.video, get_landmarks=get_landmarks)
    except CustomModelUnavailable as exc:
        raise ServiceError(409, str(exc)) from exc
    except ModelArtifactError as exc:
        raise ServiceError(503, f"The model artifact is incompatible or damaged: {exc}") from exc
    except (ValueError, RuntimeError) as exc:
        raise ServiceError(422, f"Video could not be processed: {exc}") from exc

    eval_res = evaluate_sign_attempt(
        prediction_result=pred_res,
        target_gloss=attempt.gloss,
        video_path=attempt.video,
        is_custom=attempt.is_custom,
        get_landmarks=get_landmarks,
    )

    custom_store = services.custom_signs.store
    with custom_store.lock if attempt.is_custom else nullcontext():
        if attempt.is_custom:
            artifact = custom_store.active()
            if artifact is None or artifact["revision"] != pred_res["model_revision"]:
                raise ServiceError(409, "Custom signs changed during this attempt. Try again.")
        # Record progress in database if user is authenticated
        progress_summary = None
        if attempt.user_id > 0:
            progress_summary = services.progress.record_sign_progress(
                user_id=attempt.user_id,
                gloss=attempt.gloss,
                passed=eval_res["passed"],
                score=float(eval_res["confidence"]),
                is_custom=attempt.is_custom,
                xp_gain=eval_res["xp_earned"],
            )

        return {
            "status": "success",
            "evaluation": eval_res,
            "prediction": pred_res,
            "user_progress": progress_summary,
        }
