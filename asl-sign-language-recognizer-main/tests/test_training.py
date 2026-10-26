import numpy as np
import pytest
import torch

from ml.cache import FeatureCache
from ml.io import fingerprint, write_json
from ml.model import CNNLSTM, choose_device
from ml.train import atomic_checkpoint, prepare_rows, rng_state, restore_rng, seed_everything, state_hash
from ml.evaluate import fit_temperature, validate_webcam
from ml.metrics import classification_metrics


def test_frozen_and_finetuned_gradients_and_bn_statistics():
    torch.set_num_threads(2)
    for fine in (False, True):
        model = CNNLSTM(5, pretrained=False, fine_tune=fine).train()
        before = state_hash(model.cnn[:6].state_dict())
        output = model(torch.randn(1, 2, 3, 64, 64))
        torch.nn.functional.cross_entropy(output, torch.tensor([1])).backward()
        assert output.shape == (1, 5)
        assert all(p.grad is None for p in model.cnn[:6].parameters())
        assert any(p.grad is not None for p in model.lstm.parameters())
        assert any(p.grad is not None for p in model.cnn[6:].parameters()) == fine
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001)
        optimizer.step()
        assert state_hash(model.cnn[:6].state_dict()) == before
        assert all(not m.training for m in model.cnn.modules() if isinstance(m, torch.nn.BatchNorm2d))




# [Milestone 1/3: architecture refinement]
