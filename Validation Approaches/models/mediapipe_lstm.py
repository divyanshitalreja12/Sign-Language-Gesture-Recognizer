import torch
import torch.nn as nn

class MediaPipe_LSTM(nn.Module):
    """
    Model 3 — MediaPipe Landmarks + LSTM
    
    Pipeline:
    Landmark Sequence (B, T=16, 128)
    -> Linear projection (128 -> 128)
    -> 2-layer LSTM (hidden_size=256, dropout=0.3)
    -> Linear(256, num_classes)
    
    Representation: Fixed 128D per frame (63 Left hand + 63 Right hand + 2 Presence flags)
    """
    def __init__(self, feature_dim=128, num_classes=100, hidden_size=256, num_layers=2, dropout=0.3):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Input feature projection
        self.proj = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )

        # 2-layer LSTM
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        """
        x of shape (B, T, 128)
        returns logits of shape (B, num_classes)
        """
        B, T, D = x.shape
        x_reshaped = x.view(B * T, D)
        x_proj = self.proj(x_reshaped).view(B, T, 128)

        # Temporal modeling via LSTM
        lstm_out, (hn, cn) = self.lstm(x_proj)  # (B, T, hidden_size)
        last_hidden = lstm_out[:, -1, :]        # Take final frame embedding (B, hidden_size)

        out = self.dropout(last_hidden)
        logits = self.classifier(out)          # (B, num_classes)
        return logits
