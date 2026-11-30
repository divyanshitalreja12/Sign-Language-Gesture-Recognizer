"""Dependencies scoped to one FastAPI application."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Protocol

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from numpy import ndarray

from ml.custom_train import CustomSignStore
from ml.landmarks import extract_inference_landmarks

from . import database
from .accounts import AccountService
from .custom_signs import CustomSignService
from .predictor import Predictor
from .state import MODEL_ROOT, PREVIEW_MODEL_ROOT


class ProgressRepository(Protocol):
    def get_user_progress(self, user_id: int) -> dict: ...

    def record_sign_progress(
        self, user_id: int, gloss: str, passed: bool, score: float, is_custom: bool, xp_gain: int
    ) -> dict: ...


@dataclass(frozen=True)
class AppServices:
    predictor: Predictor
    custom_signs: CustomSignService
    accounts: AccountService
    progress: ProgressRepository
    extract_landmarks: Callable[[Path], ndarray] = extract_inference_landmarks


def default_services() -> AppServices:
    custom_store = CustomSignStore()
    return AppServices(
        predictor=Predictor(MODEL_ROOT, PREVIEW_MODEL_ROOT, custom_store=custom_store),
        custom_signs=CustomSignService(custom_store),
        accounts=AccountService(database),
        progress=database,
    )


def get_services(request: Request) -> AppServices:
    return request.app.state.services


Services = Annotated[AppServices, Depends(get_services)]
security = HTTPBearer(auto_error=False)


def get_optional_current_user(
    services: Services, credentials: HTTPAuthorizationCredentials | None = Depends(security)
):
    return services.accounts.optional_user(credentials.credentials if credentials else None)
