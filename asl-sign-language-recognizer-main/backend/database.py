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




# [Milestone 2/30: architecture refinement]
