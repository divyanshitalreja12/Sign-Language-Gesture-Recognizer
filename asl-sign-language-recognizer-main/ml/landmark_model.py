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



# [Milestone 6/15: architecture refinement]
