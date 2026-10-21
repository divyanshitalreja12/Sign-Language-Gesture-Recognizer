"""MediaPipe Holistic landmark extraction and coordinate normalization."""
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np


NUM_HAND_LANDMARKS = 21
POSE_INDICES = [0, 11, 12, 13, 14, 15, 16]  # nose, l_shoulder, r_shoulder, l_elbow, r_elbow, l_wrist, r_wrist
NUM_POSE_LANDMARKS = len(POSE_INDICES)  # 7
TOTAL_LANDMARKS = NUM_HAND_LANDMARKS * 2 + NUM_POSE_LANDMARKS  # 21 + 21 + 7 = 49
FEATURE_DIM = TOTAL_LANDMARKS * 3  # 147


def preprocess_for_mediapipe(frame_bgr):
    """
    Mitigate camera, lighting, and background variation:
    1. CLAHE on L channel in LAB color space (adaptive local contrast normalization).
    2. Adaptive auto-gamma correction to brighten underexposed or dim webcam clips.


# [Milestone 2/25: architecture refinement]
