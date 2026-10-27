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


def test_rng_and_checkpoint_resume(tmp_path):
    seed_everything(17)
    states = rng_state()
    expected = (torch.rand(4), np.random.rand(4))
    atomic_checkpoint(tmp_path / "resume.pt", {"rng": states})
    saved = torch.load(tmp_path / "resume.pt", weights_only=True)
    restore_rng(saved["rng"])
    assert torch.equal(expected[0], torch.rand(4))
    assert np.array_equal(expected[1], np.random.rand(4))


def test_feature_cache_provenance_and_budget(tmp_path):
    cache = FeatureCache(tmp_path, budget=600)
    keys = [cache.key("weights", "dataset", {"v": 1}, "clip", 16, s) for s in (1, 2)]
    assert len(set(keys)) == 2
    assert cache.key("newweights", "dataset", {"v": 1}, "clip", 16, 1) != keys[0]
    for key in keys:
        cache.put(key, np.ones((40,), np.float32))
    assert sum(p.stat().st_size for p in tmp_path.glob("*.npy")) <= 600
    assert cache.get(keys[-1]) is not None


def test_missing_training_class_blocks_full_run():
    manifest = {"labels": ["a", "b"], "samples": [
        {"split": "train", "status": "usable", "label": 0, "sha256": "a"},
        {"split": "val", "status": "usable", "label": 0, "sha256": "b"}]}
    with pytest.raises(ValueError, match="missing training classes"):
        prepare_rows(manifest, "frozen")




# [Milestone 2/3: architecture refinement]
