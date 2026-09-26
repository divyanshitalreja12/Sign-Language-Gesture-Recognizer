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


def extract_raw_frame(results):
    """Extract raw (49, 3) landmarks from a MediaPipe Holistic process() result."""
    coords = np.zeros((TOTAL_LANDMARKS, 3), dtype=np.float32)

    # 1. Left Hand: [0 : 21]
    if results.left_hand_landmarks:
        for idx, lm in enumerate(results.left_hand_landmarks.landmark):
            coords[idx] = [lm.x, lm.y, lm.z]

    # 2. Right Hand: [21 : 42]
    offset = NUM_HAND_LANDMARKS
    if results.right_hand_landmarks:
        for idx, lm in enumerate(results.right_hand_landmarks.landmark):
            coords[offset + idx] = [lm.x, lm.y, lm.z]

    # 3. Pose subset: [42 : 49]
    offset = NUM_HAND_LANDMARKS * 2
    if results.pose_landmarks:
        for idx, p_idx in enumerate(POSE_INDICES):
            lm = results.pose_landmarks.landmark[p_idx]
            coords[offset + idx] = [lm.x, lm.y, lm.z]

    return coords


def normalize_landmarks(raw_seq):
    """
    Normalize coordinate sequence of shape (T, 49, 3):
    1. Center coordinates at mid-shoulder.
    2. Scale by shoulder distance for camera/zoom/body-size invariance.
    3. Return flattened shape (T, 147).
    """
    T = len(raw_seq)
    out = np.zeros((T, TOTAL_LANDMARKS, 3), dtype=np.float32)

    # Index 43 is l_shoulder, 44 is r_shoulder in our 49-point layout
    l_sh_idx = NUM_HAND_LANDMARKS * 2 + 1  # 43
    r_sh_idx = NUM_HAND_LANDMARKS * 2 + 2  # 44

    for t in range(T):
        frame = raw_seq[t].copy()
        l_sh = frame[l_sh_idx]
        r_sh = frame[r_sh_idx]

        # Check if shoulders are detected
        sh_detected = np.any(l_sh != 0) and np.any(r_sh != 0)
        if sh_detected:
            mid_shoulder = (l_sh + r_sh) / 2.0
            sh_dist = float(np.linalg.norm(l_sh - r_sh))
            scale = max(sh_dist, 0.15)
        else:
            mid_shoulder = np.zeros(3, dtype=np.float32)
            scale = 1.0

        # Center and scale non-zero points
        mask = np.any(frame != 0, axis=-1, keepdims=True)
        centered = np.where(mask, (frame - mid_shoulder) / scale, 0.0)
        out[t] = centered

    return out.reshape(T, FEATURE_DIM)


def temporal_resample(seq, target_len=30):
    """Resample sequence (T, D) to fixed target_len frames using linear interpolation."""
    T, D = seq.shape
    if T == target_len:
        return seq
    if T < 2:
        return np.repeat(seq, target_len, axis=0) if T == 1 else np.zeros((target_len, D), dtype=np.float32)

    indices = np.linspace(0, T - 1, target_len)
    resampled = np.zeros((target_len, D), dtype=np.float32)
    for d in range(D):
        resampled[:, d] = np.interp(indices, np.arange(T), seq[:, d])
    return resampled


def extract_video_landmarks(video_path, holistic=None, target_frames=30):
    """
    Process a video file into a normalized landmark tensor (target_frames, 147).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {video_path}")

    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    if not frames:
        return np.zeros((target_frames, FEATURE_DIM), dtype=np.float32)

    # Subsample if video is overly long to speed up extraction
    if len(frames) > 90:
        step = len(frames) / 90.0
        frames = [frames[int(i * step)] for i in range(90)]

    own_holistic = holistic is None
    if own_holistic:
        holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    try:
        raw_list = []
        for f in frames:
            res = holistic.process(f)
            raw_list.append(extract_raw_frame(res))
    finally:
        if own_holistic:
            holistic.close()

    raw_arr = np.array(raw_list, dtype=np.float32)
    norm_seq = normalize_landmarks(raw_arr)
    return temporal_resample(norm_seq, target_frames)
