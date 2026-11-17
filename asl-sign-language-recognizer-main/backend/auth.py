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


# [Milestone 3/25: architecture refinement]
