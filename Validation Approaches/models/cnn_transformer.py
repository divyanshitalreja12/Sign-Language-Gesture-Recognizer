import math
import torch
import torch.nn as nn
import torchvision.models as models

class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding for sequence modeling.
    """
    pe: torch.Tensor

    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        """
        x of shape (B, T, d_model)
        """
        pe = self.pe
        return x + pe[:, :x.size(1)]

class MobileNetV2_Transformer(nn.Module):
    """
    Model 2 — CNN + Transformer
    
    Pipeline:
    Video (T=16, C=3, H=224, W=224)
    -> MobileNetV2 feature extraction (ImageNet pretrained) (B, T, 1280)
    -> Projection to d_model (256)
    -> Positional Encoding
    -> 2-layer Transformer Encoder (nhead=4, dim_feedforward=512)
    -> Temporal Pooling
    -> Linear(256, num_classes)
    """
    def __init__(self, num_classes=100, d_model=256, nhead=4, num_layers=2, dim_feedforward=512, dropout=0.1, pretrained=True):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model

        # Pretrained MobileNetV2 backbone (frozen for efficient feature extraction)
        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        self.feature_extractor = mobilenet.features.eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = 1280

        # Linear projection to Transformer hidden dim
        self.projection = nn.Linear(self.feature_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=100)

        # Lightweight Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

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
        x of shape (B, T, C, H, W) or (B, T, 1280)
        returns logits of shape (B, num_classes)
        """
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x_reshaped = x.view(B * T, C, H, W)
            frame_feats = self.extract_frame_features(x_reshaped).view(B, T, self.feature_dim)
        else:
            frame_feats = x

        # Project to d_model and add positional encoding
        x_proj = self.projection(frame_feats)                  # (B, T, d_model)
        x_pos = self.pos_encoder(x_proj)                       # (B, T, d_model)

        # Transformer Encoder forward pass
        trans_out = self.transformer_encoder(x_pos)            # (B, T, d_model)
        
        # Temporal Mean Pooling across 16 frames
        temporal_pool = torch.mean(trans_out, dim=1)           # (B, d_model)

        out = self.dropout(temporal_pool)
        logits = self.classifier(out)                          # (B, num_classes)
        return logits
