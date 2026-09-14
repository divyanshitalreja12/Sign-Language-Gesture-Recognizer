import torch
import torch.nn as nn
import torchvision.models as models

class YOLO_CNN_LSTM(nn.Module):
    """
    Model 4 — YOLO + CNN + LSTM
    
    Pipeline:
    Cropped RGB Video Frames from YOLO Spatial Detector Stage (B, T=16, C=3, H=224, W=224)
    -> MobileNetV2 feature extraction (ImageNet pretrained) (B, T, 1280)
    -> 2-layer LSTM (hidden_size=256, dropout=0.3)
    -> Linear(256, num_classes)
    
    Note: YOLO acts as spatial detection/cropping stage, NOT the ASL classifier.
    """
    def __init__(self, num_classes=100, hidden_size=256, num_layers=2, dropout=0.3, pretrained=True):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Pretrained MobileNetV2 backbone (frozen for efficient feature extraction)
        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        self.feature_extractor = mobilenet.features.eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = 1280

        # 2-layer LSTM
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def extract_frame_features(self, x):
        """
        x of shape (B*T, C, H, W)
        returns tensor of shape (B*T, 1280)
        """
        chunk_size = 16
        feats_list = []
        with torch.no_grad():
            for i in range(0, x.size(0), chunk_size):
                chunk = x[i:i + chunk_size]
                f = self.feature_extractor(chunk)
                f = self.pool(f)
                feats_list.append(torch.flatten(f, 1))
        return torch.cat(feats_list, dim=0)

    def forward(self, x):
        """
        x: (B, T, C, H, W) or (B, T, 1280)
        returns: logits (B, num_classes)
        """
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x_reshaped = x.view(B * T, C, H, W)
            frame_feats = self.extract_frame_features(x_reshaped).view(B, T, self.feature_dim)
        else:
            frame_feats = x

        # Temporal modeling via LSTM
        lstm_out, (hn, cn) = self.lstm(frame_feats)            # (B, T, hidden_size)
        last_hidden = lstm_out[:, -1, :]                        # (B, hidden_size)

        out = self.dropout(last_hidden)
        logits = self.classifier(out)                          # (B, num_classes)
        return logits
