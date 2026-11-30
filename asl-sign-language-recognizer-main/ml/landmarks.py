"""MediaPipe Holistic landmark extraction and coordinate normalization."""

import cv2
import mediapipe as mp
import numpy as np

NUM_HAND_LANDMARKS = 21
POSE_INDICES = [
    0,
    11,
    12,
    13,
    14,
    15,
    16,
]  # nose, l_shoulder, r_shoulder, l_elbow, r_elbow, l_wrist, r_wrist
NUM_POSE_LANDMARKS = len(POSE_INDICES)  # 7
TOTAL_LANDMARKS = NUM_HAND_LANDMARKS * 2 + NUM_POSE_LANDMARKS  # 21 + 21 + 7 = 49
FEATURE_DIM = TOTAL_LANDMARKS * 3  # 147


def preprocess_for_mediapipe(frame_bgr):
    """
    Mitigate camera, lighting, and background variation:
    1. Downscale frame to width 480 (360p) for 4x faster CPU processing.
    2. CLAHE on L channel in LAB color space (adaptive local contrast normalization).
    3. Adaptive auto-gamma correction to brighten underexposed or dim webcam clips.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    # Downscale high-res webcam frames to 360p for fast inference without landmark degradation
    h, w = frame_bgr.shape[:2]
    if w > 480:
        scale = 480.0 / w
        frame_bgr = cv2.resize(
            frame_bgr, (480, max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    cl = clahe.apply(l_channel)

    mean_lum = float(np.mean(cl))
    if mean_lum < 95:
        gamma = max(0.6, min(2.2, np.log(128.0) / (np.log(mean_lum + 1e-5) + 1e-5)))
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype(
            "uint8"
        )
        cl = cv2.LUT(cl, table)
    elif mean_lum > 185:
        gamma = 1.3
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype(
            "uint8"
        )
        cl = cv2.LUT(cl, table)

    merged_lab = cv2.merge((cl, a_channel, b_channel))
    bgr_enhanced = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2RGB)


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
    1. Center coordinates at mid-shoulder (or fallback to nose/head).
    2. Scale by shoulder distance for camera/zoom/body-size invariance.
    3. Return flattened shape (T, 147).
    """
    T = len(raw_seq)
    out = np.zeros((T, TOTAL_LANDMARKS, 3), dtype=np.float32)

    # Index 43 is l_shoulder, 44 is r_shoulder, 42 is nose
    l_sh_idx = NUM_HAND_LANDMARKS * 2 + 1  # 43
    r_sh_idx = NUM_HAND_LANDMARKS * 2 + 2  # 44
    nose_idx = NUM_HAND_LANDMARKS * 2  # 42

    for t in range(T):
        frame = raw_seq[t].copy()
        l_sh = frame[l_sh_idx]
        r_sh = frame[r_sh_idx]
        nose = frame[nose_idx]

        # Check if shoulders are detected
        sh_detected = np.any(l_sh != 0) and np.any(r_sh != 0)
        if sh_detected:
            mid_shoulder = (l_sh + r_sh) / 2.0
            sh_dist = float(np.linalg.norm(l_sh - r_sh))
            scale = max(sh_dist, 0.15)
        elif np.any(nose != 0):
            # Fallback when shoulders are cut off near image boundary
            mid_shoulder = nose + np.array([0.0, 0.15, 0.0], dtype=np.float32)
            scale = 0.35
        else:
            mid_shoulder = np.zeros(3, dtype=np.float32)
            scale = 1.0

        # Center and scale non-zero points
        mask = np.any(frame != 0, axis=-1, keepdims=True)
        centered = np.where(mask, (frame - mid_shoulder) / scale, 0.0)
        out[t] = centered

    return out.reshape(T, FEATURE_DIM)


def temporal_resample(seq, target_len=45):
    """Resample sequence (T, D) to fixed target_len frames using linear interpolation."""
    T, D = seq.shape
    if T == target_len:
        return seq
    if T < 2:
        return (
            np.repeat(seq, target_len, axis=0)
            if T == 1
            else np.zeros((target_len, D), dtype=np.float32)
        )

    indices = np.linspace(0, T - 1, target_len)
    resampled = np.zeros((target_len, D), dtype=np.float32)
    for d in range(D):
        resampled[:, d] = np.interp(indices, np.arange(T), seq[:, d])
    return resampled


_WARM_HOLISTIC = None
_HOLISTIC_LOCK = None


def get_shared_holistic():
    global _WARM_HOLISTIC, _HOLISTIC_LOCK
    if _HOLISTIC_LOCK is None:
        from threading import Lock

        _HOLISTIC_LOCK = Lock()
    with _HOLISTIC_LOCK:
        if _WARM_HOLISTIC is None:
            _WARM_HOLISTIC = mp.solutions.holistic.Holistic(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
                smooth_landmarks=True,
                enable_segmentation=False,
            )
        return _WARM_HOLISTIC, _HOLISTIC_LOCK


def extract_video_landmark_sequence(video_path, holistic=None, *, max_frames=120, max_side=None):
    """Decode and normalize a clip's landmark sequence before temporal resampling."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {video_path}")

    frames = []
    stride = 1
    frame_index = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index % stride == 0:
                height, width = frame.shape[:2]
                if max_side is not None and max(height, width) > max_side:
                    scale = max_side / max(height, width)
                    frame = cv2.resize(
                        frame,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                frames.append(frame)
                if max_side is not None and len(frames) > 2 * max_frames:
                    frames = frames[::2]
                    stride *= 2
            frame_index += 1
    finally:
        cap.release()

    if not frames:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)

    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[int(index * step)] for index in range(max_frames)]

    if holistic is not None:
        raw_list = []
        for frame in frames:
            res = holistic.process(preprocess_for_mediapipe(frame))
            raw_list.append(extract_raw_frame(res))
    else:
        shared_h, lock = get_shared_holistic()
        with lock:
            raw_list = []
            for frame in frames:
                res = shared_h.process(preprocess_for_mediapipe(frame))
                raw_list.append(extract_raw_frame(res))

    return normalize_landmarks(np.array(raw_list, dtype=np.float32))


def extract_video_landmarks(video_path, holistic=None, target_frames=45):
    """Process a clip into a normalized landmark tensor of shape (target_frames, 147)."""
    sequence = extract_video_landmark_sequence(video_path, holistic)
    return temporal_resample(sequence, target_frames)


def extract_inference_landmarks(video_path):
    """Bound video processing for interactive inference while retaining the full clip."""
    return extract_video_landmark_sequence(video_path, max_frames=60, max_side=640)


ENHANCED_FEATURE_DIM = 705


def compute_enhanced_features(coords):
    """
    Compute 705 kinematic, local-shape, and face-relative features from (T, 147) base coords:
    - Base positions: (T, 147)
    - Velocity (Δp): (T, 147)
    - Acceleration (Δ²p): (T, 147)
    - Hand-to-Nose relative vectors: (T, 126)
    - Wrist-relative hand shapes: (T, 126)
    - Inter-finger distances: (T, 12)
    """
    T = coords.shape[0]
    pts = coords.reshape(T, TOTAL_LANDMARKS, 3)

    # 1. Base positions
    base = coords

    # 2. Velocity
    vel = np.zeros_like(pts)
    vel[1:] = pts[1:] - pts[:-1]
    vel_flat = vel.reshape(T, -1)

    # 3. Acceleration
    acc = np.zeros_like(vel)
    acc[1:] = vel[1:] - vel[:-1]
    acc_flat = acc.reshape(T, -1)

    # 4. Hand-to-Nose relative vectors (chin vs cheek vs mouth vs chest)
    lh = pts[:, 0:21, :]
    rh = pts[:, 21:42, :]
    nose = pts[:, 42:43, :]
    lh_to_nose = np.where(np.any(lh != 0, axis=-1, keepdims=True), lh - nose, 0.0).reshape(T, -1)
    rh_to_nose = np.where(np.any(rh != 0, axis=-1, keepdims=True), rh - nose, 0.0).reshape(T, -1)
    hand_to_nose = np.concatenate([lh_to_nose, rh_to_nose], axis=-1)

    # 5. Hand-local coordinates (wrist-relative canonical hand shape)
    l_wrist = pts[:, 0:1, :]
    r_wrist = pts[:, 21:22, :]
    lh_local = np.where(np.any(lh != 0, axis=-1, keepdims=True), lh - l_wrist, 0.0).reshape(T, -1)
    rh_local = np.where(np.any(rh != 0, axis=-1, keepdims=True), rh - r_wrist, 0.0).reshape(T, -1)
    hand_local = np.concatenate([lh_local, rh_local], axis=-1)

    # 6. Inter-finger and wrist distances (pinching, fist, open palm)
    def finger_dists(h):
        t_tip = h[:, 4, :]
        i_tip = h[:, 8, :]
        m_tip = h[:, 12, :]
        r_tip = h[:, 16, :]
        p_tip = h[:, 20, :]
        w_pt = h[:, 0, :]
        active = np.any(h != 0, axis=(1, 2))[:, None]

        d_ti = np.linalg.norm(t_tip - i_tip, axis=-1, keepdims=True)
        d_tm = np.linalg.norm(t_tip - m_tip, axis=-1, keepdims=True)
        d_iw = np.linalg.norm(i_tip - w_pt, axis=-1, keepdims=True)
        d_mw = np.linalg.norm(m_tip - w_pt, axis=-1, keepdims=True)
        d_rw = np.linalg.norm(r_tip - w_pt, axis=-1, keepdims=True)
        d_pw = np.linalg.norm(p_tip - w_pt, axis=-1, keepdims=True)
        dists = np.concatenate([d_ti, d_tm, d_iw, d_mw, d_rw, d_pw], axis=-1)
        return np.where(active, dists, 0.0)

    finger_features = np.concatenate([finger_dists(lh), finger_dists(rh)], axis=-1)

    return np.concatenate(
        [base, vel_flat, acc_flat, hand_to_nose, hand_local, finger_features], axis=-1
    ).astype(np.float32)
