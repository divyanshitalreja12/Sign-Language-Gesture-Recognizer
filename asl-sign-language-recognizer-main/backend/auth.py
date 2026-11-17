"""Authentication utilities: password hashing and JWT token management.

Uses Python standard library (hashlib, hmac, base64) for secure, zero-dependency
PBKDF2-HMAC-SHA256 password hashing and HMAC-SHA256 signed JWT tokens.
"""
from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
import secrets
from typing import Any, Dict, Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.database import create_user, get_user_by_id, get_user_by_username_or_email


JWT_SECRET = os.getenv("JWT_SECRET", "asl-learning-secret-key-prod-987123")
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_HOURS = 72

security = HTTPBearer(auto_error=False)



# [Milestone 5/25: architecture refinement]
