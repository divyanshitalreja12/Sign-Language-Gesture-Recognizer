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


# [Milestone 3/15: architecture refinement]
