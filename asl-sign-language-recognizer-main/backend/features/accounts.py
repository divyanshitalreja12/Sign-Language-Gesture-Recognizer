"""Account registration and sign-in routes."""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from ..services import Services, get_optional_current_user

router = APIRouter()


class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str


class LoginRequest(BaseModel):
    username_or_email: str
    password: str


@router.post("/api/v1/auth/register")
def register(req: RegisterRequest, services: Services):
    """Register a new user account."""
    return services.accounts.register(req.username, req.email, req.password)


@router.post("/api/v1/auth/login")
def login(req: LoginRequest, services: Services):
    """Authenticate existing user and return JWT bearer token."""
    return services.accounts.login(req.username_or_email, req.password)


@router.get("/api/v1/auth/me")
def get_current_user_profile(user: dict = Depends(get_optional_current_user)):
    """Get current user account profile and metrics."""
    return {"user": user}
