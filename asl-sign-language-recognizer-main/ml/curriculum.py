"""Curriculum specification and reference video indexing for ASL Learning Path.

Organizes the 100 WLASL signs into progressive thematic levels with signing hints,
and resolves high-quality reference video clips for both standard and custom signs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


CURRICULUM_PATH = Path("data/wlasl100/metadata/curriculum.json")
LABEL_MAP_PATH = Path("data/wlasl100/metadata/label_map.json")
RECORDS_PATH = Path("data/wlasl100/metadata/records.json")
ARCHIVE_DIR = Path("data/wlasl100/processed_archive")
WEB_VIDEOS_DIR = Path("data/wlasl100/web_reference_videos")


# [Milestone 2/35: architecture refinement]
