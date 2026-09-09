# pyrefly: ignore [missing-import]
import torch    
# pyrefly: ignore [missing-import]
import torchvision.transforms as T

class ImagePreprocessor:
    """
    Applies ImageNet normalization and converts uint8 numpy arrays to PyTorch Tensors.
    Mean: [0.485, 0.456, 0.406]
    Std:  [0.229, 0.224, 0.225]
    """
    def __init__(self):
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def preprocess_sequence(self, frames_np):
        """
        Args:
            frames_np: numpy array of shape (T, H, W, C), uint8 [0, 255]
        Returns:
            tensor: torch.Tensor of shape (T, C, H, W), float32 normalized
        """
        tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        return (tensor - mean) / std
