"""Account validation, authentication, and browser session data."""

from typing import Any, Protocol

from .auth import create_access_token, decode_access_token, hash_password, verify_password
from .errors import ServiceError

MIN_USERNAME_LENGTH = 3
MIN_PASSWORD_LENGTH = 6


class AccountRepository(Protocol):
    def create_user(
        self, username: str, email: str, password_hash: str, salt: str
    ) -> dict[str, Any]: ...
    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None: ...
    def get_user_by_username_or_email(self, identifier: str) -> dict[str, Any] | None: ...


class AccountService:
    def __init__(self, repository: AccountRepository):
        self.repository = repository

    def register(self, username: str, email: str, password: str):
        username = username.strip().lower()
        email = email.strip().lower()
        if len(username) < MIN_USERNAME_LENGTH:
            raise ServiceError(400, "Username must be at least 3 characters")
        if "@" not in email or "." not in email:
            raise ServiceError(400, "Invalid email address")
        if len(password) < MIN_PASSWORD_LENGTH:
            raise ServiceError(400, "Password must be at least 6 characters")

        find_user = self.repository.get_user_by_username_or_email
        if find_user(username) or find_user(email):
            raise ServiceError(409, "A user with that username or email already exists")

        password_hash, salt = hash_password(password)
        user = self.repository.create_user(username, email, password_hash, salt)
        return self._session(user)

    def login(self, identifier: str, password: str):
        user = self.repository.get_user_by_username_or_email(identifier)
        if not user or not verify_password(password, user["password_hash"], user["salt"]):
            raise ServiceError(401, "Invalid credentials")
        return self._session(user)

    def optional_user(self, token: str | None):
        payload = decode_access_token(token) if token else None
        if payload:
            user = self.repository.get_user_by_id(int(payload["sub"]))
            if user:
                return user

        return {
            "id": 0,
            "username": "guest",
            "email": "guest@asl-learn.local",
            "xp": 0,
            "streak": 1,
            "is_guest": True,
        }

    @staticmethod
    def _session(user):
        return {
            "status": "success",
            "token": create_access_token(user["id"], user["username"]),
            "user": {
                key: value for key, value in user.items() if key not in ("password_hash", "salt")
            },
        }
