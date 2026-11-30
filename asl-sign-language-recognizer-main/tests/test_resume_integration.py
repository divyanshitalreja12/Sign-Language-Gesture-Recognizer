"""Exercise the actual training/checkpoint loop with a tiny deterministic test model."""

import importlib

import torch
from torch import nn

from ml.io import sha256, write_json

training = importlib.import_module("ml.offline.training")


class TinyCNNLSTM(nn.Module):
    def __init__(self, num_classes, pretrained=True, fine_tune=False):
        super().__init__()
        self.cnn = nn.Linear(1, 1)
        self.lstm = nn.LSTM(3, 4, num_layers=2, batch_first=True)
        self.classifier = nn.Linear(4, num_classes)
        self.fine_tune = False

    def classify(self, x):
        return self.classifier(self.lstm(x)[0][:, -1])


class TinyInputs:
    def __init__(self, model, *args):
        self.model = model

    def batch(self, rows, view=None):
        return torch.tensor([[[r["label"] / 5, 0.2, 0.3]] * 2 for r in rows], dtype=torch.float32)

    def forward(self, batch):
        return self.model.classify(batch)


def test_interrupted_resume_matches_uninterrupted_training(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "CNNLSTM", TinyCNNLSTM)
    monkeypatch.setattr(training, "ClipInputs", TinyInputs)
    monkeypatch.setattr(training, "choose_device", lambda _: (torch.device("cpu"), "test CPU"))
    dummy = tmp_path / "dummy.bin"
    dummy.write_bytes(b"fixture only; no fabricated research data")
    rows = [
        {
            "video_id": str(i),
            "label": i // 2,
            "gloss": str(i // 2),
            "split": "train",
            "status": "usable",
            "path": str(dummy),
            "sha256": sha256(dummy),
        }
        for i in range(10)
    ]
    manifest = tmp_path / "manifest.json"
    write_json(
        manifest,
        {"labels": [str(i) for i in range(5)], "samples": rows, "fingerprint": "test-only"},
    )
    config = {
        "stage": "sanity",
        "frames": 16,
        "seed": 17,
        "epochs": 3,
        "patience": 10,
        "batch_size": 2,
        "effective_batch": 4,
        "learning_rate": 0.001,
        "cnn_learning_rate": 0.00001,
        "weight_decay": 0,
        "augmentation_views": 0,
        "device": "cpu",
    }
    cfg = tmp_path / "config.json"
    write_json(cfg, config)
    training.train(manifest, cfg, tmp_path / "full")
    original_evaluate = training.evaluate_rows
    calls = 0

    def interrupt_on_second_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(training, "evaluate_rows", interrupt_on_second_epoch)
    training.train(manifest, cfg, tmp_path / "resumed")
    monkeypatch.setattr(training, "evaluate_rows", original_evaluate)
    training.train(manifest, cfg, tmp_path / "resumed", resume=tmp_path / "resumed/latest.pt")
    full = torch.load(tmp_path / "full/latest.pt", weights_only=True)
    resumed = torch.load(tmp_path / "resumed/latest.pt", weights_only=True)
    assert full["epoch"] == resumed["epoch"] == 2
    assert full["scheduler"] == resumed["scheduler"]
    for key in full["model"]:
        assert torch.equal(full["model"][key], resumed["model"][key]), key
    assert full["validation_metrics"] == resumed["validation_metrics"]
