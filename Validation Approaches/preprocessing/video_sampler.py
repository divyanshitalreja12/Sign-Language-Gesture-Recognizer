import numpy as np
import cv2
import torch
import torch.nn.functional as F

class VideoSampler:
    """
    Uniformly samples T frames from a video clip and resizes to (target_size, target_size).
    """
    def __init__(self, num_frames=16, target_size=224):
        self.num_frames = num_frames
        self.target_size = target_size

    def sample_from_frames(self, frame_list):
        """
        Args:
            frame_list: List of numpy arrays (H, W, C) in BGR or RGB format.
        Returns:
            sampled_frames: numpy array of shape (num_frames, target_size, target_size, C)
        """
        total_frames = len(frame_list)
        if total_frames == 0:
            # Return dummy zero frames if empty
            return np.zeros((self.num_frames, self.target_size, self.target_size, 3), dtype=np.uint8)

        if total_frames >= self.num_frames:
            # Uniformly select frame indices
            indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        else:
            # Pad by duplicating the last frame if clip is too short
            indices = list(range(total_frames))
            while len(indices) < self.num_frames:
                indices.append(total_frames - 1)
            indices = np.array(indices)

        sampled = []
        for idx in indices:
            frame = frame_list[idx]
            if frame.shape[0] != self.target_size or frame.shape[1] != self.target_size:
                frame = cv2.resize(frame, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR)
            sampled.append(frame)

        return np.array(sampled, dtype=np.uint8)

    def sample_from_video_path(self, video_path):
        """
        Reads video from file and samples num_frames.
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()

        return self.sample_from_frames(frames)
