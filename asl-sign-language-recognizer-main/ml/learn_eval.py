"""Kinematic diagnostic evaluator for interactive ASL learning.

Evaluates user sign attempts against target glosses and generates actionable,
kinematic-based feedback on hand count, spatial elevation, movement dynamics,
and common confusion patterns.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ml.curriculum import SIGN_HINTS, get_curriculum, resolve_reference_video
from ml.landmarks import extract_video_landmarks


# Curated confusion tips between commonly confused signs
CONFUSION_TIPS: Dict[Tuple[str, str], str] = {
    ("mother", "father"): "For 'mother', touch your chin with your thumb; for 'father', touch your forehead.",
    ("father", "mother"): "For 'father', touch your forehead; for 'mother', touch your chin.",
    ("drink", "eat"): "'Drink' tilts a C-cup shape toward your mouth, while 'eat' taps bunched fingertips to your lips.",
    ("eat", "drink"): "'Eat' taps pinched fingers to the lips; 'drink' tilts a curved cup shape.",
    ("yes", "no"): "'Yes' is a nodding fist from the wrist; 'no' snaps the index and middle fingers to the thumb.",
    ("good", "bad"): "'Good' places dominant fingers on lips and drops into flat palm; 'bad' flips outward facing down.",
    ("water", "drink"): "'Water' repeatedly taps a 'W' hand shape against your chin; 'drink' uses a C-hand shape tilting.",
    ("book", "school"): "'Book' opens two joined flat palms; 'school' claps the dominant palm twice onto the base palm.",
    ("man", "woman"): "'Man' moves from forehead to chest; 'woman' moves from chin to chest.",
    ("me", "you"): "'Me' points directly to your own chest; 'you' points forward toward the other person.",
}


def analyze_kinematics(video_path: Path) -> Dict[str, Any]:
    """Extract MediaPipe landmarks from user clip to diagnose kinematics."""
    try:
        # Extract at 30 frames
        coords = extract_video_landmarks(video_path, target_frames=30)
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "hands_detected_ratio": 0.0,
            "left_hand_active": False,
            "right_hand_active": False,
            "hand_count": 0,
            "avg_elevation": 0.0,
            "motion_energy": 0.0,
        }

    # 49 keypoints:
    # 0..6: 7 pose points (nose=0, l_shoulder=1, r_shoulder=2, l_elbow=3, r_elbow=4, l_wrist=5, r_wrist=6)
    # 7..27: 21 left hand points
    # 28..48: 21 right hand points
    pts = coords.reshape(30, 49, 3)

    # Hand presence
    left_hand_pts = pts[:, 7:28, :]
    right_hand_pts = pts[:, 28:49, :]

    left_present = np.any(np.abs(left_hand_pts) > 1e-4, axis=(1, 2))
    right_present = np.any(np.abs(right_hand_pts) > 1e-4, axis=(1, 2))

    lh_ratio = float(np.mean(left_present))
    rh_ratio = float(np.mean(right_present))
    any_hand_ratio = float(np.mean(left_present | right_present))

    # Detect active hands
    left_active = lh_ratio >= 0.25
    right_active = rh_ratio >= 0.25
    active_hand_count = (1 if left_active else 0) + (1 if right_active else 0)

    # Elevation: y-position relative to nose (0) and shoulders (1, 2)
    # MediaPipe: y is inverted (lower y = higher up in the frame)
    nose_y = pts[:, 0, 1]
    shoulders_y = (pts[:, 1, 1] + pts[:, 2, 1]) / 2.0

    all_hand_y = []
    if left_active:
        all_hand_y.extend(left_hand_pts[left_present, :, 1].flatten())
    if right_active:
        all_hand_y.extend(right_hand_pts[right_present, :, 1].flatten())

    if all_hand_y:
        avg_hand_y = float(np.mean(all_hand_y))
        avg_nose_y = float(np.mean(nose_y))
        avg_shoulder_y = float(np.mean(shoulders_y))
        # Elevation score: negative means above shoulders towards nose/head, positive means below shoulders
        elevation_rel_shoulder = avg_shoulder_y - avg_hand_y
    else:
        elevation_rel_shoulder = 0.0

    # Motion energy: frame-to-frame displacement of active hands
    disp_l = np.linalg.norm(np.diff(left_hand_pts, axis=0), axis=-1).mean() if left_active else 0.0
    disp_r = np.linalg.norm(np.diff(right_hand_pts, axis=0), axis=-1).mean() if right_active else 0.0
    motion_energy = float(disp_l + disp_r)

    return {
        "success": True,
        "hands_detected_ratio": any_hand_ratio,
        "left_hand_active": left_active,
        "right_hand_active": right_active,
        "hand_count": active_hand_count,
        "elevation": elevation_rel_shoulder,
        "motion_energy": motion_energy,
    }


def evaluate_sign_attempt(
    prediction_result: Dict[str, Any],
    target_gloss: str,
    video_path: Path,
    is_custom: bool = False,
) -> Dict[str, Any]:
    """Evaluate a user attempt against a target gloss and output diagnostic guidance."""
    target = target_gloss.strip().lower()
    top1 = prediction_result.get("top1") or {}
    top5 = prediction_result.get("top5") or []

    top1_gloss = (top1.get("gloss") or "").lower()
    top1_score = float(top1.get("score") or 0.0)

    # Find score of the target gloss if in top 5
    target_score = 0.0
    target_rank = -1
    for rank, entry in enumerate(top5):
        if entry["gloss"].lower() == target:
            target_score = float(entry["score"])
            target_rank = rank + 1
            break

    # Passing criteria:
    # 1. Direct top-1 match with reasonable confidence (>= 0.45)
    # 2. Or high score (>= 0.60)
    passed = False
    if top1_gloss == target and top1_score >= 0.45:
        passed = True
    elif target_score >= 0.60:
        passed = True
    elif target_rank == 1 and not prediction_result.get("rejected", False):
        passed = True

    # Check kinematic features from the user's video
    kinematics = analyze_kinematics(video_path)

    # Generate feedback
    tips: List[str] = []
    praise: str = ""

    # Look up target hint from curriculum
    target_hint = SIGN_HINTS.get(target, {})
    expected_hand_count = target_hint.get("hand_count")
    expected_pos = target_hint.get("position", "")

    if passed:
        praise = f"Outstanding! You nailed '{target_gloss}' with {top1_score * 100:.1f}% confidence."
        tips.append("Your hand shape, positioning, and motion cadence matched the reference accurately.")
        xp_earned = 15
    else:
        xp_earned = 0
        praise = f"Almost! Your attempt was close, but the model identified '{top1_gloss or 'unclear'}' instead."

        # Diagnostic 1: Hand visibility
        if kinematics["hands_detected_ratio"] < 0.40:
            tips.append("Your hands were not detected consistently. Keep both hands clearly within the camera frame.")

        # Diagnostic 2: Hand count mismatch
        if expected_hand_count == "two" and kinematics["hand_count"] == 1:
            tips.append(f"Notice: '{target}' requires both hands working together. Make sure both hands are engaged.")
        elif expected_hand_count == "one" and kinematics["hand_count"] == 2 and not is_custom:
            tips.append(f"Notice: '{target}' is typically signed with just one dominant hand.")

        # Diagnostic 3: Spatial elevation
        if "mouth" in expected_pos or "chin" in expected_pos or "face" in expected_pos:
            if kinematics["elevation"] < 0.05 and kinematics["hands_detected_ratio"] >= 0.4:
                tips.append(f"Position tip: Raise your hand higher toward your chin/face for '{target}'.")
        elif "chest" in expected_pos:
            if kinematics["elevation"] > 0.35:
                tips.append(f"Position tip: Lower your hand slightly to chest level for '{target}'.")

        # Diagnostic 4: Movement dynamic
        if kinematics["motion_energy"] < 0.005 and kinematics["hands_detected_ratio"] >= 0.4:
            tips.append("Motion tip: Try signing with a more fluid, dynamic motion rather than holding still.")

        # Diagnostic 5: Confusion pair guidance
        pair_key = (target, top1_gloss)
        if pair_key in CONFUSION_TIPS:
            tips.append(f"💡 Key Difference: {CONFUSION_TIPS[pair_key]}")

        # General hint fallback
        if target_hint.get("tip"):
            tips.append(f"Signing Rule: {target_hint['tip']}")

    return {
        "passed": passed,
        "target_gloss": target_gloss,
        "predicted_gloss": top1_gloss,
        "confidence": top1_score if top1_gloss == target else target_score,
        "target_rank": target_rank,
        "praise": praise,
        "feedback": tips,
        "xp_earned": xp_earned,
        "kinematics": {
            "hands_detected": kinematics["hands_detected_ratio"] >= 0.4,
            "active_hand_count": kinematics["hand_count"],
            "motion_energy": round(kinematics["motion_energy"], 4),
        },
    }


# [Milestone 40/40: architecture refinement]
