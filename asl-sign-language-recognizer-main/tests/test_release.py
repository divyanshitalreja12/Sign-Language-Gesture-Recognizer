import pytest
import torch

from ml.evaluate import freeze_release, predict
from ml.io import read_json, sha256, write_json
from ml.train import atomic_checkpoint


def fixtures(tmp_path, seeds=(17, 42, 123)):
    checkpoints, calibrations = [], []
    for i, seed in enumerate(seeds):
        checkpoint = tmp_path / f"seed-{i}.pt"
        metrics = {"top1": 0.2 + i / 10, "macro_recall": 0.2, "loss": 2.0}
        atomic_checkpoint(
            checkpoint,
            {
                "config": {"seed": seed, "stage": "frozen", "frames": 16},
                "dataset_fingerprint": "fixture",
                "labels": ["book"],
                "validation_metrics": metrics,
            },
        )
        calibration = tmp_path / f"calibration-{i}.json"
        write_json(
            calibration, {"checkpoint_sha256": sha256(checkpoint), "dataset_fingerprint": "fixture"}
        )
        checkpoints.append(str(checkpoint))
        calibrations.append(str(calibration))
    return checkpoints, calibrations


def test_release_selects_only_validation_and_is_immutable(tmp_path):
    checkpoints, calibrations = fixtures(tmp_path)
    output = tmp_path / "release.json"
    freeze_release(checkpoints, calibrations, output)
    result = read_json(output)
    assert result["application_checkpoint_sha256"] == sha256(checkpoints[2])
    with pytest.raises(ValueError, match="already exists"):
        freeze_release(checkpoints, calibrations, output)


def test_duplicate_seed_and_mismatched_calibration_rejected(tmp_path):
    checkpoints, calibrations = fixtures(tmp_path, seeds=(17, 17, 123))
    with pytest.raises(ValueError, match="seeds"):
        freeze_release(checkpoints, calibrations, tmp_path / "release.json")
    write_json(calibrations[0], {"checkpoint_sha256": "wrong", "dataset_fingerprint": "fixture"})
    with pytest.raises(ValueError, match="Calibration"):
        freeze_release(checkpoints, calibrations, tmp_path / "release.json")


def test_corrupted_prediction_artifact_is_rejected_before_loading(tmp_path):
    write_json(tmp_path / "artifact.json", {"checksums": {"model.pt": "incorrect"}})
    (tmp_path / "model.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        predict(tmp_path, "does-not-exist.mp4", "cpu")


def test_real_model_export_predict_and_rejection_contract(tmp_path, clip):
    from ml.evaluate import export_model, export_preview
    from ml.model import CNNLSTM
    from ml.video import PREPROCESS

    torch.set_num_threads(2)
    model = CNNLSTM(6, pretrained=False).eval()
    checkpoint = tmp_path / "test-only.pt"
    atomic_checkpoint(
        checkpoint,
        {
            "schema_version": 1,
            "model": model.state_dict(),
            "config": {"stage": "frozen", "frames": 16, "seed": 17},
            "labels": list("abcdef"),
            "preprocessing": PREPROCESS,
            "dataset_fingerprint": "synthetic-test-fixture",
            "validation_metrics": {
                "top1": 0.2,
                "top5": 0.8,
                "macro_recall": 0.2,
                "macro_f1": 0.2,
                "loss": 2.0,
            },
        },
    )
    calibration = tmp_path / "cal.json"
    write_json(
        calibration,
        {
            "checkpoint_sha256": sha256(checkpoint),
            "dataset_fingerprint": "synthetic-test-fixture",
            "temperature": 1.0,
            "threshold": 1.0,
            "threshold_status": "test-fixture",
        },
    )
    release = tmp_path / "release.json"
    write_json(
        release,
        {
            "application_checkpoint_sha256": sha256(checkpoint),
            "entries": [
                {
                    "checkpoint": str(checkpoint),
                    "sha256": sha256(checkpoint),
                    "calibration": str(calibration),
                    "calibration_sha256": sha256(calibration),
                }
            ],
        },
    )
    artifact = tmp_path / "export"
    export_model(release, artifact)
    result = predict(artifact, clip, "cpu")
    assert result["rejected"] and result["top1"] is None
    assert len(result["top5"]) == 5
    assert all(result["top5"][i]["score"] >= result["top5"][i + 1]["score"] for i in range(4))
    assert result["latency_ms"] > 0
    preview = tmp_path / "preview"
    export_preview(checkpoint, calibration, preview)
    preview_metadata = read_json(preview / "artifact.json")
    assert preview_metadata["release_status"] == "provisional_validation"
    assert preview_metadata["validation_metrics"]["top1"] == 0.2
    # A changed packaged label file must fail checksum validation, even if valid JSON.
    write_json(artifact / "labels.json", list("fedcba"))
    with pytest.raises(ValueError, match="checksum"):
        predict(artifact, clip, "cpu")
