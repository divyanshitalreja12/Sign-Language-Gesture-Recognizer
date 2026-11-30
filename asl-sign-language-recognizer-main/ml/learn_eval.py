"""Kinematic diagnostic evaluator for interactive ASL learning.

Evaluates user sign attempts against target glosses and generates actionable,
kinematic-based feedback on hand count, spatial elevation, movement dynamics,
and common confusion patterns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ml.curriculum import SIGN_HINTS
from ml.landmarks import (
    NUM_HAND_LANDMARKS,
    TOTAL_LANDMARKS,
    extract_video_landmarks,
    temporal_resample,
)

# Curated confusion tips between commonly confused signs
CONFUSION_TIPS: Dict[Tuple[str, str], str] = {
    (
        "mother",
        "father",
    ): "For 'mother', touch your chin with your thumb; for 'father', touch your forehead.",
    ("father", "mother"): "For 'father', touch your forehead; for 'mother', touch your chin.",
    (
        "mother",
        "woman",
    ): "For 'mother', tap your open 5-hand thumb on your chin; for 'woman', move your thumb from chin down to chest.",
    (
        "woman",
        "mother",
    ): "For 'woman', move your thumb from chin down to touch your chest; for 'mother', keep your thumb at your chin.",
    (
        "man",
        "woman",
    ): "'Man' moves from forehead down to chest; 'woman' moves from chin down to chest.",
    (
        "woman",
        "man",
    ): "'Woman' touches the chin before chest; 'man' touches the forehead before chest.",
    (
        "drink",
        "eat",
    ): "'Drink' tilts a C-cup shape toward your mouth; 'eat' taps bunched fingertips to your lips.",
    (
        "eat",
        "drink",
    ): "'Eat' taps pinched fingers to the lips; 'drink' tilts a curved cup shape toward your mouth.",
    (
        "yes",
        "no",
    ): "'Yes' nods a closed 'S' fist from the wrist; 'no' snaps index and middle fingers to the thumb.",
    (
        "no",
        "yes",
    ): "'No' snaps index and middle fingers to the thumb; 'yes' nods an 'S' fist down from the wrist.",
    (
        "apple",
        "candy",
    ): "'Apple' twists a bent index knuckle against your cheek; 'candy' twists an extended index finger at the jaw.",
    (
        "candy",
        "apple",
    ): "'Candy' twists an extended index finger at the jaw; 'apple' twists a bent knuckle into the cheek.",
    (
        "book",
        "school",
    ): "'Book' opens two joined flat palms; 'school' claps the dominant palm twice onto the base palm.",
    (
        "school",
        "book",
    ): "'School' claps the dominant palm onto the base palm; 'book' opens two joined palms like a hinge.",
    (
        "chair",
        "table",
    ): "'Chair' taps curved fingers down twice; 'table' crosses forearms horizontally.",
    (
        "table",
        "chair",
    ): "'Table' taps horizontal forearms together; 'chair' taps curved index/middle fingers.",
    (
        "who",
        "what",
    ): "'Who' wiggles your index finger at your chin; 'what' shakes both open palms up at chest/waist level.",
    (
        "what",
        "who",
    ): "'What' shakes both open palms up; 'who' wiggles an index finger in front of the chin.",
    (
        "white",
        "like",
    ): "'White' pulls an open palm from chest into bunched fingers; 'like' pinches thumb and middle finger from chest.",
    (
        "like",
        "white",
    ): "'Like' pulls thumb and middle finger forward; 'white' closes all 5 fingers into an O-bunch.",
    (
        "black",
        "brown",
    ): "'Black' swipes index finger across forehead; 'brown' slides a 'B' hand down the cheek.",
    ("brown", "black"): "'Brown' slides down the cheek; 'black' strokes across the brow.",
    (
        "study",
        "book",
    ): "'Study' flutters fingertips toward an open palm; 'book' opens two joined flat palms.",
    (
        "accident",
        "meet",
    ): "'Accident' clashes knuckles forcefully in the center; 'meet' gently brings knuckles together.",
    (
        "help",
        "give",
    ): "'Help' places a fist on a flat palm and lifts; 'give' pushes flattened O-hands forward.",
    (
        "good",
        "bad",
    ): "'Good' places fingers on lips and drops to flat palm; 'bad' flips outward facing down.",
    (
        "water",
        "drink",
    ): "'Water' repeatedly taps a 'W' handshape against your chin; 'drink' tilts a C-cup shape.",
}


def analyze_kinematics(
    video_path: Path, precomputed_coords=None, *, get_landmarks=None
) -> Dict[str, Any]:
    """Diagnose hand presence, elevation, and motion from the clip's landmarks."""
    try:
        if precomputed_coords is not None:
            coords = precomputed_coords
        elif get_landmarks is not None:
            coords = temporal_resample(get_landmarks(), 30)
        else:
            coords = extract_video_landmarks(video_path, target_frames=30)
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "hands_detected_ratio": 0.0,
            "left_hand_active": False,
            "right_hand_active": False,
            "hand_count": 0,
            "elevation": 0.0,
            "motion_energy": 0.0,
        }

    pts = coords.reshape(-1, TOTAL_LANDMARKS, 3)

    # Hand presence
    left_hand_pts = pts[:, :NUM_HAND_LANDMARKS, :]
    right_hand_pts = pts[:, NUM_HAND_LANDMARKS : 2 * NUM_HAND_LANDMARKS, :]

    left_present = np.any(np.abs(left_hand_pts) > 1e-4, axis=(1, 2))
    right_present = np.any(np.abs(right_hand_pts) > 1e-4, axis=(1, 2))

    lh_ratio = float(np.mean(left_present))
    rh_ratio = float(np.mean(right_present))
    any_hand_ratio = float(np.mean(left_present | right_present))

    # Detect active hands
    left_active = lh_ratio >= 0.25
    right_active = rh_ratio >= 0.25
    active_hand_count = (1 if left_active else 0) + (1 if right_active else 0)

    # Pose points follow the two hands. Lower y is higher in the frame.
    pose = pts[:, 2 * NUM_HAND_LANDMARKS :, :]
    shoulders_y = pose[:, 1:3, 1].mean(axis=1)

    all_hand_y = []
    if left_active:
        all_hand_y.extend(left_hand_pts[left_present, :, 1].flatten())
    if right_active:
        all_hand_y.extend(right_hand_pts[right_present, :, 1].flatten())

    if all_hand_y:
        avg_hand_y = float(np.mean(all_hand_y))
        avg_shoulder_y = float(np.mean(shoulders_y))
        elevation_rel_shoulder = avg_shoulder_y - avg_hand_y
    else:
        elevation_rel_shoulder = 0.0

    # Motion energy: frame-to-frame displacement of active hands
    disp_l = np.linalg.norm(np.diff(left_hand_pts, axis=0), axis=-1).mean() if left_active else 0.0
    disp_r = (
        np.linalg.norm(np.diff(right_hand_pts, axis=0), axis=-1).mean() if right_active else 0.0
    )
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
    precomputed_coords: Optional[np.ndarray] = None,
    *,
    get_landmarks=None,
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

    # Check kinematic features from the user's video (reusing precomputed coords / get_landmarks when available)
    kinematics = analyze_kinematics(
        video_path, precomputed_coords=precomputed_coords, get_landmarks=get_landmarks
    )

    # Generate feedback
    tips: List[str] = []
    praise: str = ""

    # Look up target hint from curriculum
    target_hint = SIGN_HINTS.get(target, {})
    expected_hand_count = target_hint.get("hand_count")
    expected_pos = target_hint.get("position", "")

    if passed:
        praise = (
            f"Outstanding! You nailed '{target_gloss}' with {top1_score * 100:.1f}% confidence."
        )
        tips.append(
            "Your hand shape, positioning, and motion cadence matched the reference accurately."
        )
        xp_earned = 15
    else:
        xp_earned = 0
        praise = f"Almost! Your attempt was close, but the model identified '{top1_gloss or 'unclear'}' instead."

        # Diagnostic 1: Identified Gesture Mismatch vs Expected
        if top1_gloss and top1_gloss != target:
            tips.append(
                f"Gesture Mismatch: Model identified '{top1_gloss}' (confidence {top1_score * 100:.1f}%) instead of '{target_gloss}'."
            )
        else:
            tips.append(
                f"Gesture Mismatch: Gesture could not be confidently identified as '{target_gloss}'."
            )

        # Diagnostic 2: Hand count check
        if expected_hand_count == "two" and kinematics["hand_count"] < 2:
            tips.append(
                f"Hand Count: '{target_gloss}' requires BOTH hands engaged, but only {kinematics['hand_count']} active hand was detected."
            )
        elif expected_hand_count == "one" and kinematics["hand_count"] > 1 and not is_custom:
            tips.append(
                f"Hand Count: '{target_gloss}' is signed using ONE dominant hand, but 2 active hands were detected."
            )

        # Diagnostic 3: Spatial elevation / Placement
        if any(
            p in expected_pos
            for p in ["mouth", "chin", "face", "forehead", "cheek", "temple", "ear"]
        ):
            if kinematics["elevation"] < 0.05 and kinematics["hands_detected_ratio"] >= 0.40:
                tips.append(
                    f"Placement Error: Hands were held too low. '{target_gloss}' should be placed near your {expected_pos}."
                )
        elif "chest" in expected_pos or "waist" in expected_pos:
            if kinematics["elevation"] > 0.35 and kinematics["hands_detected_ratio"] >= 0.40:
                tips.append(
                    f"Placement Error: Hands were positioned too high. Lower your hands to {expected_pos} level."
                )

        # Diagnostic 4: Motion dynamics
        if kinematics["motion_energy"] < 0.005 and kinematics["hands_detected_ratio"] >= 0.40:
            tips.append(
                f"Movement: Gesture was held too still. Ensure you perform the '{target_hint.get('motion', 'gesture')}' clearly."
            )

        # Diagnostic 5: Hand visibility
        if kinematics["hands_detected_ratio"] < 0.40:
            tips.append(
                "Visibility: Hand landmarks were lost. Keep both hands clearly within the camera frame."
            )

        # Diagnostic 6: Confusion pair guidance
        pair_key = (target, top1_gloss)
        if pair_key in CONFUSION_TIPS:
            tips.append(f"💡 Key Distinction: {CONFUSION_TIPS[pair_key]}")

        # Diagnostic 7: Correct Technique guide
        if target_hint.get("tip"):
            tips.append(f"Correct Technique: {target_hint['tip']}")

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
