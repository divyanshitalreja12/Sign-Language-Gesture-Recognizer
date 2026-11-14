"""Database access layer using SQLite for user authentication and learning progress.

Provides thread-safe connections, migrations, and operations for users,
mastery progress, and custom signs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional


DB_PATH = Path("data/app.db")


def get_db_connection() -> sqlite3.Connection:
    """Create a connection with foreign keys and dict-like row factories."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row


# [Milestone 3/30: architecture refinement]
