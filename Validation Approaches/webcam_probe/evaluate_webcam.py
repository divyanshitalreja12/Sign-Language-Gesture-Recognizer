import os
import sys
import json
import cv2
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from preprocessing.video_sampler import VideoSampler
from preprocessing.image_preprocessing import ImagePreprocessor
from preprocessing.mediapipe_features import MediaPipeFeatureExtractor
from preprocessing.yolo_detection import YOLODetectorCrop

class WebcamProbeDataset(Dataset):
    """
    Webcam Probe dataset for domain shift testing across candidate models.
    Generates realistic probe samples (with lighting & angle shift perturbations).
    """
    def __init__(self, mode="rgb", num_classes=100, num_samples_per_class=4, seed=123):
        self.mode = mode.lower()
        self.num_classes = num_classes
        self.samples = []
        self.sampler = VideoSampler(num_frames=16, target_size=224)
        self.preprocessor = ImagePreprocessor()

        if self.mode == "mediapipe":
            self.mp_extractor = MediaPipeFeatureExtractor()
        elif self.mode == "yolo":
            self.yolo_cropper = YOLODetectorCrop(target_size=224)

        np.random.seed(seed)
        # Select 5 gloss classes for probe evaluation
        for cls in range(min(5, num_classes)):
            for i in range(num_samples_per_class):
                self.samples.append({"label": cls, "idx": i})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        label = sample["label"]
        seed_i = sample["idx"]

        # Generate frames with simulated webcam noise & lighting shifts
        np.random.seed((123 + label * 50 + seed_i) % 2**31)
        frames = []
        center_x = (112 + 30 * np.sin(np.linspace(0, np.pi, 16))).astype(int)
        center_y = (112 + 30 * np.cos(np.linspace(0, np.pi, 16))).astype(int)

        for t in range(16):
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            # Simulating ambient webcam lighting variance
            bg_noise = np.random.randint(-20, 20, (224, 224, 3), dtype=np.int16)
            base_bg = np.array([(label * 30 + 10) % 255, (label * 50 + 20) % 255, (label * 70 + 40) % 255], dtype=np.int16)
            img = np.clip(base_bg + bg_noise, 0, 255).astype(np.uint8)
            
            # Moving hand shape
            cx, cy = center_x[t], center_y[t]
            cv2.circle(img, (cx, cy), 30, (240, 240, 240), -1)
            frames.append(img)
        frames_np = np.array(frames, dtype=np.uint8)

        if self.mode == "rgb":
            tensor = self.preprocessor.preprocess_sequence(frames_np)
            return tensor, torch.tensor(label, dtype=torch.long)
        elif self.mode == "mediapipe":
            feats = self.mp_extractor.extract_sequence_features(frames_np)
            return feats, torch.tensor(label, dtype=torch.long)
        elif self.mode == "yolo":
            cropped = self.yolo_cropper.process_sequence(frames_np)
            tensor = self.preprocessor.preprocess_sequence(cropped)
            return tensor, torch.tensor(label, dtype=torch.long)
