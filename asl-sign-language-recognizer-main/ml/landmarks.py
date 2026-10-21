"""MediaPipe Holistic landmark extraction and coordinate normalization."""
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np


NUM_HAND_LANDMARKS = 21
POSE_INDICES = [0, 11, 12, 13, 14, 15, 16]  # nose, l_shoulder, r_shoulder, l_elbow, r_elbow, l_wrist, r_wrist


# [Milestone 1/25: architecture refinement]
