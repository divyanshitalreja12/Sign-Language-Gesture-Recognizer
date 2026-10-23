"""Spatial-Temporal 1D-CNN + BiLSTM + Attention classifier for landmark trajectories."""
import torch
from torch import nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):


# [Milestone 1/15: architecture refinement]
