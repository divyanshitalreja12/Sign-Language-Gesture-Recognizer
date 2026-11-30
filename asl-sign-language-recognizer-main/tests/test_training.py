import numpy as np
import pytest
import torch

from ml.cache import FeatureCache
from ml.evaluate import fit_temperature, validate_webcam
from ml.io import fingerprint, write_json
from ml.metrics import classification_metrics
from ml.model import CNNLSTM, choose_device
from ml.train import (
    atomic_checkpoint,
    prepare_rows,
    restore_rng,
    rng_state,
    seed_everything,
    state_hash,
)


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
        assert all(
            not m.training for m in model.cnn.modules() if isinstance(m, torch.nn.BatchNorm2d)
        )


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
    manifest = {
        "labels": ["a", "b"],
        "samples": [
            {"split": "train", "status": "usable", "label": 0, "sha256": "a"},
            {"split": "val", "status": "usable", "label": 0, "sha256": "b"},
        ],
    }
    with pytest.raises(ValueError, match="missing training classes"):
        prepare_rows(manifest, "frozen")


def test_temperature_fit_does_not_increase_validation_loss():
    logits = np.array([[9, 0], [9, 0], [0, 9]], dtype=np.float32)
    targets = np.array([0, 1, 1])
    t = fit_temperature(logits, targets)
    assert (
        classification_metrics(logits / t, targets, ["a", "b"])["loss"]
        <= classification_metrics(logits, targets, ["a", "b"])["loss"]
    )


def test_webcam_signers_cannot_leak_between_roles(tmp_path):
    rows = [
        {"video_id": "a", "role": "calibration", "signer_id": "person1", "sha256": "one"},
        {"video_id": "b", "role": "test", "signer_id": "person1", "sha256": "two"},
    ]
    path = tmp_path / "webcam.json"
    write_json(path, {"labels": ["book"], "samples": rows, "fingerprint": fingerprint(rows)})
    with pytest.raises(ValueError, match="disjoint"):
        validate_webcam(path, ["book"])


def test_cpu_device_probe():
    device, note = choose_device("cpu")
    assert device.type == "cpu"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS not available")
def test_mps_cpu_prediction_parity():
    seed_everything(17)
    model = CNNLSTM(5, pretrained=False).eval()
    clip = torch.randn(1, 2, 3, 64, 64)
    with torch.no_grad():
        cpu = model(clip)
        accelerated = model.to("mps")(clip.to("mps")).cpu()
    torch.testing.assert_close(cpu, accelerated, atol=1e-4, rtol=1e-4)
