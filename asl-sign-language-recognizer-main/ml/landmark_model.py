"""Spatial-Temporal 1D-CNN + BiLSTM + Attention classifier for landmark trajectories."""
import torch
from torch import nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    """Learned temporal attention pooling over frame sequence."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False)
        )

    def forward(self, x):
        # x: (Batch, Time, Hidden)
        scores = self.attn(x)  # (Batch, Time, 1)
        weights = F.softmax(scores, dim=1)  # (Batch, Time, 1)
        pooled = torch.sum(x * weights, dim=1)  # (Batch, Hidden)
        return pooled, weights


class ConvTemporalBlock(nn.Module):
    """Residual 1D convolutional block to extract local temporal finger dynamics."""
    def __init__(self, channels, kernel_size=3, dropout=0.2):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (Batch, Channels, Time)
        res = x
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return F.gelu(out + res)


class LandmarkClassifier(nn.Module):
    """
    State-of-the-art Spatial-Temporal Landmark Model for ASL.
    Input shape: (Batch, Frames=45, Coordinates=705 or 147)
    """
    def __init__(self, in_features=705, num_classes=100, hidden_dim=512, lstm_layers=3, dropout=0.3):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.lstm_layers = lstm_layers

        # 1. Feature projection
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # 2. Multi-scale 1D Temporal Convolutions (finger dynamics & local motion)
        self.tconv1 = ConvTemporalBlock(hidden_dim, kernel_size=3, dropout=dropout)
        self.tconv2 = ConvTemporalBlock(hidden_dim, kernel_size=5, dropout=dropout)

        # 3. Bidirectional LSTM for full trajectory modeling
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.35 if lstm_layers > 1 else 0.0
        )

        # 4. Temporal Attention Pooling
        self.attention = TemporalAttention(hidden_dim * 2)

        # 5. Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        # x: (Batch, Time, in_features)
        h = self.input_proj(x)  # (Batch, Time, Hidden)

        # Transpose for Conv1d: (Batch, Hidden, Time)
        h = h.transpose(1, 2)
        h = self.tconv1(h)
        h = self.tconv2(h)
        h = h.transpose(1, 2)  # Back to (Batch, Time, Hidden)

        # BiLSTM
        lstm_out, _ = self.lstm(h)  # (Batch, Time, Hidden*2)

        # Attention pooling
        pooled, attn_weights = self.attention(lstm_out)  # (Batch, Hidden*2)

        # Classification logits
        logits = self.classifier(pooled)  # (Batch, num_classes)
        return logits


# [Milestone 15/15: architecture refinement]
