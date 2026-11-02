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
CUSTOM_SIGNS_DIR = Path("data/custom_signs")


LEVEL_DEFINITIONS = [
    {
        "id": "level-1",
        "title": "Level 1: Daily Essentials & Questions",
        "description": "Fundamental conversational words and question markers for everyday exchange.",
        "icon": "💬",
        "words": [
            "yes", "no", "help", "fine", "who", "what", "how", "now",
            "later", "before", "last", "year", "time", "right", "wrong", "same", "but"
        ],
    },
    {
        "id": "level-2",
        "title": "Level 2: Food & Drinks",
        "description": "Common nourishment, fruit, meal, and dining vocabulary.",
        "icon": "🍎",
        "words": [
            "drink", "eat", "apple", "candy", "corn", "fish", "orange",
            "pizza", "cook", "full"
        ],
    },
    {
        "id": "level-3",
        "title": "Level 3: People, Family & Animals",
        "description": "Words for relatives, professions, identity, and domestic animals.",
        "icon": "👥",
        "words": [
            "family", "mother", "man", "woman", "son", "cousin", "doctor",
            "secretary", "deaf", "hearing", "meet", "kiss", "dog", "cow", "bird"
        ],
    },
    {
        "id": "level-4",
        "title": "Level 4: Everyday Objects & Places",
        "description": "Household items, attire, learning venues, and calendar occasions.",
        "icon": "🏠",
        "words": [
            "book", "chair", "table", "bed", "clothes", "shirt", "jacket",
            "hat", "computer", "letter", "paper", "medicine", "city", "school",
            "africa", "thursday", "birthday", "thanksgiving", "graduate"
        ],
    },
    {
        "id": "level-5",
        "title": "Level 5: Colors & Descriptions",
        "description": "Visual hues, physical dimensions, temperature, and quantity descriptors.",
        "icon": "🎨",
        "words": [
            "black", "blue", "brown", "color", "dark", "pink", "purple",
            "white", "cool", "hot", "thin", "tall", "short", "many", "all"
        ],
    },
    {
        "id": "level-6",
        "title": "Level 6: Actions, Verbs & Dynamic Signs",
        "description": "Dynamic verbs, movement signs, and complex two-handed gestures.",
        "icon": "⚡",
        "words": [
            "go", "walk", "dance", "play", "study", "work", "want", "give",
            "tell", "pull", "change", "finish", "forget", "enjoy", "like",
            "can", "decide", "need", "paint", "cheat", "basketball", "bowling",
            "accident", "language"
        ],
    },
]

# Signing tips and kinematic hints for signs
SIGN_HINTS: Dict[str, Dict[str, str]] = {
    "yes": {
        "tip": "Make an 'S' fist and nod it forward from the wrist twice like a nodding head.",
        "hand_count": "one",
        "position": "chest/shoulder",
        "motion": "wrist nod down",
    },
    "no": {
        "tip": "Snap your index and middle fingers together with your thumb quickly.",
        "hand_count": "one",
        "position": "chest",
        "motion": "quick finger snap",
    },
    "help": {
        "tip": "Place your dominant 'thumbs up' fist on top of your flat non-dominant palm, then lift both together.",
        "hand_count": "two",
        "position": "chest rising up",
        "motion": "upward lift",
    },
    "book": {
        "tip": "Put both flat palms together, then open them like opening a book, keeping pinkies joined.",
        "hand_count": "two",
        "position": "chest level",
        "motion": "palms open outward",
    },
    "drink": {
        "tip": "Form a 'C' hand shape as if holding a cup, and tilt it toward your mouth.",
        "hand_count": "one",
        "position": "mouth",
        "motion": "tilting toward face",
    },
    "eat": {
        "tip": "Bring your pinched fingertips (O-shape) repeatedly to your lips.",
        "hand_count": "one",
        "position": "mouth/lips",
        "motion": "repeated tap at mouth",
    },
    "mother": {
        "tip": "Place your open dominant thumb against your chin with fingers spread open.",
        "hand_count": "one",
        "position": "chin",
        "motion": "tap thumb on chin",
    },
    "computer": {
        "tip": "Make a 'C' hand shape and sweep it along your non-dominant forearm.",
        "hand_count": "two",
        "position": "forearm",
        "motion": "circular/sweeping along arm",
    },
    "family": {
        "tip": "Form 'F' hand shapes with both hands touching at index/thumb, then circle out and join pinkies.",
        "hand_count": "two",
        "position": "chest",
        "motion": "horizontal outward circle",
    },
    "school": {
        "tip": "Clap your dominant flat palm downward onto your non-dominant palm twice.",
        "hand_count": "two",
        "position": "chest",
        "motion": "horizontal downward clap",
    },
}


def build_curriculum(save: bool = True) -> Dict[str, Any]:
    """Scan archive and metadata to generate comprehensive curriculum JSON."""
    records_by_gloss: Dict[str, List[Dict[str, Any]]] = {}
    if RECORDS_PATH.exists():
        with open(RECORDS_PATH) as f:
            records = json.load(f)
        for r in records:
            vid = r.get("video_id")
            if vid and (ARCHIVE_DIR / f"{vid}.mp4").exists():
                records_by_gloss.setdefault(r["gloss"], []).append(r)

    # Sort candidates by preference: signschool/asl5200 > others, reasonable length
    best_video_by_gloss: Dict[str, str] = {}
    for gloss, items in records_by_gloss.items():
        # Prefer signschool or asl5200 sources if available
        def _score(item):
            src = str(item.get("source", "")).lower()
            src_score = 10 if "signschool" in src else (8 if "asl" in src else 5)
            split_score = 3 if item.get("split") == "train" else (2 if item.get("split") == "val" else 1)
            return src_score + split_score

        best = max(items, key=_score)
        best_video_by_gloss[gloss] = best["video_id"]

    processed_levels = []
    total_words = 0

    for lvl in LEVEL_DEFINITIONS:
        words_data = []
        for word in lvl["words"]:
            vid_id = best_video_by_gloss.get(word, "")
            hint = SIGN_HINTS.get(word, {
                "tip": f"Perform the natural sign for '{word}'. Keep hand shapes distinct and within frame.",
                "hand_count": "one_or_two",
                "position": "chest/face",
                "motion": "clear gesture",
            })
            words_data.append({
                "gloss": word,
                "video_id": vid_id,
                "video_url": f"/api/v1/learn/reference/{word}",
                "tip": hint.get("tip"),
                "hand_count": hint.get("hand_count"),
                "position": hint.get("position"),
                "motion": hint.get("motion"),
                "is_custom": False,
            })
            total_words += 1

        processed_levels.append({
            "id": lvl["id"],
            "title": lvl["title"],
            "description": lvl["description"],
            "icon": lvl["icon"],
            "words": words_data,
        })

    curriculum = {
        "total_levels": len(processed_levels),
        "total_words": total_words,
        "levels": processed_levels,
    }

    if save:
        CURRICULUM_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CURRICULUM_PATH, "w") as f:
            json.dump(curriculum, f, indent=2)

    return curriculum


def get_curriculum(include_custom: bool = True) -> Dict[str, Any]:
    """Return cached curriculum or build it, appending custom signs as an active level."""
    if not CURRICULUM_PATH.exists():
        data = build_curriculum(save=True)
    else:
        with open(CURRICULUM_PATH) as f:
            data = json.load(f)

    if include_custom and CUSTOM_SIGNS_DIR.exists():
        custom_words = []
        for sign_dir in sorted(CUSTOM_SIGNS_DIR.iterdir()):
            if not sign_dir.is_dir() or sign_dir.name.startswith("."):
                continue
            sign_name = sign_dir.name
            # Look for video clips
            clips = sorted(list(sign_dir.glob("*.webm")) + list(sign_dir.glob("*.mp4")))
            if clips:
                custom_words.append({
                    "gloss": sign_name,
                    "video_id": clips[0].stem,
                    "video_url": f"/api/v1/learn/reference/{sign_name}?custom=true",
                    "tip": f"User-created custom sign '{sign_name}'. Matches your recorded demonstration.",
                    "hand_count": "dynamic",
                    "position": "custom",
                    "motion": "custom motion",
                    "is_custom": True,
                })

        if custom_words:
            custom_level = {
                "id": "level-custom",
                "title": "Level 7: 🌟 My Custom Signs",
                "description": "Your own recorded and trained custom sign library.",
                "icon": "✨",
                "words": custom_words,
            }
            # Deep copy to avoid mutating cache
            res = {
                "total_levels": data["total_levels"] + 1,
                "total_words": data["total_words"] + len(custom_words),
                "levels": list(data["levels"]) + [custom_level],
            }
            return res

    return data


def resolve_reference_video(gloss: str, is_custom: bool = False) -> Optional[Path]:
    """Resolve file path to the reference video for a standard or custom sign."""
    clean_gloss = gloss.lower().strip()
    if is_custom or (CUSTOM_SIGNS_DIR / clean_gloss).is_dir():
        custom_dir = CUSTOM_SIGNS_DIR / clean_gloss
        if custom_dir.is_dir():
            clips = sorted(list(custom_dir.glob("*.webm")) + list(custom_dir.glob("*.mp4")))
            if clips:
                return clips[0]

    # 1. Prefer web-compatible H.264 video
    web_clip = WEB_VIDEOS_DIR / f"{clean_gloss}.mp4"
    if web_clip.is_file():
        return web_clip

    # 2. Standard WLASL sign fallback to processed_archive
    curriculum = get_curriculum(include_custom=False)
    for lvl in curriculum.get("levels", []):
        for w in lvl.get("words", []):
            if w["gloss"].lower() == clean_gloss:
                vid_id = w.get("video_id")
                if vid_id:
                    candidate = ARCHIVE_DIR / f"{vid_id}.mp4"
                    if candidate.exists():
                        return candidate

    # Fallback to direct search in records.json
    if RECORDS_PATH.exists():
        with open(RECORDS_PATH) as f:
            records = json.load(f)
        for r in records:
            if r.get("gloss", "").lower() == gloss.lower():
                vid = r.get("video_id")
                candidate = ARCHIVE_DIR / f"{vid}.mp4"
                if candidate.exists():
                    return candidate

    return None


if __name__ == "__main__":
    curr = build_curriculum(save=True)
    print(f"Successfully generated curriculum with {curr['total_words']} words across {curr['total_levels']} levels.")


# [Milestone 35/35: architecture refinement]
