"""EfficientNet-B2 backbone + 3-layer LSTM + frame-level attention classifier."""

import torch
from torch import nn
from torchvision.models import EfficientNet_B2_Weights, efficientnet_b2

# EfficientNet-B2 produces 1408-dim features (vs MobileNetV2's 1280-dim).
WEIGHTS = "EfficientNet_B2_Weights.IMAGENET1K_V1"
_CNN_FEATURE_DIM = 1408
_LSTM_HIDDEN = 512
_LSTM_LAYERS = 3
_ATTN_HEADS = 8


class FrameAttention(nn.Module):
    """Lightweight self-attention that re-weights frames before classification."""

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: (batch, time, embed_dim)
        attended, _ = self.attn(x, x, x)
        return self.norm(x + attended)  # residual connection


class CNNLSTM(nn.Module):
    def __init__(self, num_classes=100, pretrained=True, fine_tune=False):
        super().__init__()
        weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_b2(weights=weights)
        # Keep feature extractor (everything except the classifier head).
        self.cnn = backbone.features
        self.pool = backbone.avgpool  # AdaptiveAvgPool2d → (1, 1) output

        self.lstm = nn.LSTM(
            _CNN_FEATURE_DIM,
            _LSTM_HIDDEN,
            num_layers=_LSTM_LAYERS,
            batch_first=True,
            dropout=0.3,
        )
        self.attention = FrameAttention(_LSTM_HIDDEN, num_heads=_ATTN_HEADS, dropout=0.1)
        self.dropout = nn.Dropout(0.4)
        self.classifier = nn.Linear(_LSTM_HIDDEN, num_classes)
        self.fine_tune = fine_tune

        # Freeze the entire CNN by default.
        for parameter in self.cnn.parameters():
            parameter.requires_grad = False

        if fine_tune:
            # Unfreeze the last two MBConv stages + the final conv (layers 6-8).
            for block in list(self.cnn.children())[6:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True

        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Keep BN stats fixed even while fine-tuning affine parameters.
        for module in self.cnn.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                module.eval()
        return self

    def encode(self, clips):
        """Extract per-frame CNN embeddings.  Returns (batch, time, feature_dim)."""
        batch, time, channels, height, width = clips.shape
        flat = clips.reshape(batch * time, channels, height, width)
        pieces = []
        # Process in chunks of 8 to stay within MPS memory limits.
        for part in flat.split(8):
            if self.fine_tune:
                feat = self.pool(self.cnn(part)).flatten(1)
            else:
                with torch.no_grad():
                    feat = self.pool(self.cnn(part)).flatten(1)
            pieces.append(feat)
        return torch.cat(pieces).reshape(batch, time, _CNN_FEATURE_DIM)

    def classify(self, features):
        """LSTM → frame attention → mean-pool → classifier."""
        lstm_out, _ = self.lstm(features)  # (B, T, H)
        attended = self.attention(lstm_out)  # (B, T, H) – weighted frames
        pooled = attended.mean(dim=1)  # (B, H) – temporal mean pool
        return self.classifier(self.dropout(pooled))

    def forward(self, clips):
        return self.classify(self.encode(clips))


def choose_device(request="auto"):
    if request == "cpu":
        return torch.device("cpu"), "CPU explicitly selected"
    if torch.backends.mps.is_available():
        try:
            with torch.random.fork_rng(devices=[]):
                probe = nn.LSTM(
                    _CNN_FEATURE_DIM, _LSTM_HIDDEN, num_layers=_LSTM_LAYERS, batch_first=True
                ).to("mps")
                x = torch.zeros(1, 4, _CNN_FEATURE_DIM, device="mps", requires_grad=True)
                probe(x)[0].square().mean().backward()
                torch.mps.synchronize()
                del probe, x
            torch.mps.empty_cache()
            return torch.device("mps"), "MPS LSTM forward/backward smoke test passed"
        except RuntimeError as exc:
            reason = f"MPS probe failed; CPU fallback: {exc}"
    else:
        reason = "MPS unavailable; CPU fallback"
    if request == "mps":
        raise RuntimeError(reason)
    return torch.device("cpu"), reason
