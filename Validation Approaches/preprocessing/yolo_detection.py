import numpy as np
import cv2
import torch

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

class YOLODetectorCrop:
    """
    Pretrained YOLO spatial detection stage.
    Detects person / hand bounding box in video frames, crops the detected region, and resizes to target_size (224x224).
    If detection confidence is low or YOLO is unavailable, falls back to full frame crop.
    
    Spatial Detector -> Crop -> MobileNetV2 -> LSTM Classifier
    """
    def __init__(self, model_size='yolov8n.pt', target_size=224, conf_thresh=0.25):
        self.target_size = target_size
        self.conf_thresh = conf_thresh
        self.detector_type = "Pretrained YOLOv8 Nano (Person/Body Crop)"
        self.yolo_model = None

        if HAS_YOLO:
            try:
                # Load lightweight pretrained YOLO detector
                self.yolo_model = YOLO(model_size)
            except Exception as e:
                print(f"[YOLODetectorCrop] Note: Could not download/initialize YOLO weights ({e}). Using full-frame fallback crop.")

    def crop_frame(self, frame_rgb):
        """
        Args:
            frame_rgb: numpy array (H, W, 3) uint8
        Returns:
            cropped: numpy array (target_size, target_size, 3) uint8
        """
        h, w, c = frame_rgb.shape
        crop_box = [0, 0, w, h]  # Default: full frame

        if self.yolo_model is not None:
            try:
                results_list = list(self.yolo_model(frame_rgb, verbose=False, conf=self.conf_thresh))
                if len(results_list) > 0:
                    first_res = results_list[0]
                    boxes = getattr(first_res, 'boxes', None)
                    if boxes is not None and len(boxes) > 0:
                        conf = getattr(boxes, 'conf', None)
                        xyxy_boxes = getattr(boxes, 'xyxy', None)
                        if conf is not None and xyxy_boxes is not None:
                            best_idx = int(torch.argmax(conf).item())
                            xyxy = xyxy_boxes[best_idx].cpu().numpy()
                            x1, y1, x2, y2 = map(int, xyxy)
                            # Add padding margin around crop
                            margin = 10
                            x1, y1 = max(0, x1 - margin), max(0, y1 - margin)
                            x2, y2 = min(w, x2 + margin), min(h, y2 + margin)
                            if (x2 - x1) > 20 and (y2 - y1) > 20:
                                crop_box = [x1, y1, x2, y2]
            except Exception:
                pass  # Fallback to full frame on exception

        x1, y1, x2, y2 = crop_box
        cropped = frame_rgb[y1:y2, x1:x2]
        if cropped.shape[0] != self.target_size or cropped.shape[1] != self.target_size:
            cropped = cv2.resize(cropped, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR)
        return cropped

    def process_sequence(self, frames_rgb):
        """
        Args:
            frames_rgb: numpy array (T, H, W, 3)
        Returns:
            cropped_frames: numpy array (T, target_size, target_size, 3)
        """
        cropped_seq = []
        for frame in frames_rgb:
            cropped = self.crop_frame(frame)
            cropped_seq.append(cropped)
        return np.array(cropped_seq, dtype=np.uint8)
