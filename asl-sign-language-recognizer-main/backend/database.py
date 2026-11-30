"""Database access layer using SQLite for user authentication and learning progress.

Provides thread-safe connections, migrations, and operations for users,
mastery progress, and custom signs.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

DB_PATH = Path(os.getenv("SIGNSCOPE_DATA_DIR", "data")) / "app.db"


def get_db_connection() -> sqlite3.Connection:
    """Create a connection with foreign keys and dict-like row factories."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Initialize SQLite database tables."""
    conn = get_db_connection()
    with conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                xp INTEGER DEFAULT 0,
                streak INTEGER DEFAULT 0,
                last_active TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_progress (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                gloss TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'learning',
                best_score REAL DEFAULT 0.0,
                attempts INTEGER DEFAULT 1,
                is_custom INTEGER DEFAULT 0,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                UNIQUE(user_id, gloss)
            );

            CREATE TABLE IF NOT EXISTS user_custom_signs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                sign_name TEXT NOT NULL,
                clip_count INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                UNIQUE(user_id, sign_name)
            );
        """)
    conn.close()


# Ensure DB exists on import
init_db()


def create_user(username: str, email: str, password_hash: str, salt: str) -> Dict[str, Any]:
    """Insert a new user record."""
    conn = get_db_connection()
    now = datetime.now(timezone.utc).isoformat()
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO users (username, email, password_hash, salt, xp, streak, last_active, created_at)
                VALUES (?, ?, ?, ?, 0, 1, ?, ?)
                """,
                (username.lower().strip(), email.lower().strip(), password_hash, salt, now, now),
            )
            user_id = cursor.lastrowid
        return get_user_by_id(user_id)
    finally:
        conn.close()


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Fetch user by primary ID."""
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT id, username, email, xp, streak, last_active, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_user_by_username_or_email(identifier: str) -> Optional[Dict[str, Any]]:
    """Fetch full user row (including password_hash and salt) by username or email."""
    conn = get_db_connection()
    clean = identifier.lower().strip()
    try:
        row = conn.execute(
            """
            SELECT id, username, email, password_hash, salt, xp, streak, last_active, created_at
            FROM users WHERE username = ? OR email = ?
            """,
            (clean, clean),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def record_sign_progress(
    user_id: int,
    gloss: str,
    passed: bool,
    score: float,
    is_custom: bool = False,
    xp_gain: int = 0,
) -> Dict[str, Any]:
    """Update or insert progress for a sign, updating XP and streak."""
    conn = get_db_connection()
    now = datetime.now(timezone.utc).isoformat()
    gloss_clean = gloss.lower().strip()
    status = "mastered" if passed else "learning"

    try:
        with conn:
            # Check existing progress
            existing = conn.execute(
                "SELECT id, status, best_score, attempts FROM user_progress WHERE user_id = ? AND gloss = ?",
                (user_id, gloss_clean),
            ).fetchone()

            if existing:
                new_best = max(existing["best_score"], score)
                # Once mastered, keep as mastered
                new_status = (
                    "mastered" if (existing["status"] == "mastered" or passed) else "learning"
                )
                conn.execute(
                    """
                    UPDATE user_progress
                    SET status = ?, best_score = ?, attempts = attempts + 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_status, new_best, now, existing["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO user_progress (user_id, gloss, status, best_score, attempts, is_custom, updated_at)
                    VALUES (?, ?, ?, ?, 1, ?, ?)
                    """,
                    (user_id, gloss_clean, status, score, 1 if is_custom else 0, now),
                )

            # Update user XP
            if xp_gain > 0:
                conn.execute(
                    "UPDATE users SET xp = xp + ?, last_active = ? WHERE id = ?",
                    (xp_gain, now, user_id),
                )

        return get_user_progress(user_id)
    finally:
        conn.close()


def get_user_progress(user_id: int) -> Dict[str, Any]:
    """Return summary dictionary of a user's mastered and practicing signs."""
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT gloss, status, best_score, attempts, is_custom, updated_at FROM user_progress WHERE user_id = ?",
            (user_id,),
        ).fetchall()

        user = conn.execute(
            "SELECT xp, streak, last_active FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()

        progress_map = {}
        mastered_count = 0
        learning_count = 0

        for r in rows:
            g = r["gloss"]
            st = r["status"]
            if st == "mastered":
                mastered_count += 1
            else:
                learning_count += 1
            progress_map[g] = {
                "status": st,
                "best_score": round(r["best_score"], 3),
                "attempts": r["attempts"],
                "is_custom": bool(r["is_custom"]),
                "updated_at": r["updated_at"],
            }

        return {
            "user_id": user_id,
            "xp": user["xp"] if user else 0,
            "streak": user["streak"] if user else 1,
            "mastered_count": mastered_count,
            "learning_count": learning_count,
            "total_practiced": len(rows),
            "signs": progress_map,
        }
    finally:
        conn.close()
