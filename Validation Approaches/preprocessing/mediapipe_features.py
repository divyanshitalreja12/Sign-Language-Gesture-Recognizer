import numpy as np
import torch
import cv2

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False

class MediaPipeFeatureExtractor:
    """
    Extracts fixed 128D MediaPipe landmark feature vector per frame:
    - Left Hand: 21 3D coordinates (x, y, z) = 63 values
    - Right Hand: 21 3D coordinates (x, y, z) = 63 values
    - Hand Presence Flags: 2 binary values (left_present, right_present)
    Total dimension = 63 + 63 + 2 = 128 features per frame.
    
    If MediaPipe fails to detect a hand or is unavailable, zero-filling + 0.0 presence flag is used.
    """
    def __init__(self):
        self.feature_dim = 128
        self.mp_hands = None
        self.hands = None

        if HAS_MEDIAPIPE:
            try:
                if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'hands'):
                    self.mp_hands = mp.solutions.hands
                    self.hands = self.mp_hands.Hands(
                        static_image_mode=False,
                        max_num_hands=2,
                        min_detection_confidence=0.3,
                        min_tracking_confidence=0.3
                    )
            except Exception:
                self.hands = None

    def extract_frame_features(self, frame_rgb):
        """
        Args:
            frame_rgb: numpy array (H, W, 3) uint8 in RGB format
        Returns:
            feat_128: numpy array of shape (128,) float32
        """
        left_coords = np.zeros(63, dtype=np.float32)
        right_coords = np.zeros(63, dtype=np.float32)
        left_flag = 0.0
        right_flag = 0.0

        if HAS_MEDIAPIPE and self.hands is not None:
            try:
                results = self.hands.process(frame_rgb)
                if results.multi_hand_landmarks and results.multi_handedness:
                    for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                        label = handedness.classification[0].label.lower()
                        coords = []
                        for lm in hand_landmarks.landmark:
                            coords.extend([lm.x, lm.y, lm.z])
                        coords = np.array(coords, dtype=np.float32)

                        if 'left' in label:
                            left_coords = coords
                            left_flag = 1.0
                        else:
                            right_coords = coords
                            right_flag = 1.0
            except Exception:
                pass  # Fallback to zero-filled features on detection error

        feat_128 = np.concatenate([left_coords, right_coords, [left_flag, right_flag]]).astype(np.float32)
        return feat_128

    def extract_sequence_features(self, frames_rgb):
        """
        Args:
            frames_rgb: numpy array (T, H, W, 3)
        Returns:
            tensor: torch.Tensor of shape (T, 128), float32
        """
        seq_feats = []
        for frame in frames_rgb:
            feat = self.extract_frame_features(frame)
            seq_feats.append(feat)
        seq_feats = np.array(seq_feats, dtype=np.float32)
        return torch.from_numpy(seq_feats)
