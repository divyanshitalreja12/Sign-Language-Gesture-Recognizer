"""Freeze the validation-selected release and export its artifacts."""

import statistics
from pathlib import Path

import torch

from ..io import read_json, sha256, write_json
from ..metrics import classification_metrics, probabilities, rejection_metrics, selection_key
from .evaluation import collect
from .training import atomic_checkpoint


def freeze_release(checkpoints, calibrations, output):
    if len(checkpoints) != 3 or len(calibrations) != 3:
        raise ValueError("Release requires three checkpoints and corresponding calibrations")
    if Path(output).exists():
        raise ValueError("Release lock already exists; never overwrite an evaluated release")
    entries, configs, seeds, datasets, labels = [], [], set(), set(), []
    for checkpoint, calibration in zip(checkpoints, calibrations):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"]["stage"] == "sanity":
            raise ValueError("Cannot release a sanity checkpoint")
        digest = sha256(checkpoint)
        cal = read_json(calibration)
        if (
            cal["checkpoint_sha256"] != digest
            or cal["dataset_fingerprint"] != saved["dataset_fingerprint"]
        ):
            raise ValueError("Calibration does not belong to checkpoint/dataset")
        configuration = {k: v for k, v in saved["config"].items() if k not in {"seed", "device"}}
        configs.append(configuration)
        seeds.add(saved["config"]["seed"])
        datasets.add(saved["dataset_fingerprint"])
        labels.append(saved["labels"])
        entries.append(
            {
                "checkpoint": str(Path(checkpoint).resolve()),
                "sha256": digest,
                "calibration": str(Path(calibration).resolve()),
                "calibration_sha256": sha256(calibration),
                "seed": saved["config"]["seed"],
                "validation": saved["validation_metrics"],
            }
        )
    if seeds != {17, 42, 123} or len(datasets) != 1 or any(c != configs[0] for c in configs):
        raise ValueError("Release requires seeds 17/42/123, one configuration, and one dataset")
    if any(label != labels[0] for label in labels):
        raise ValueError("Release vocabularies differ")
    application = max(entries, key=lambda x: selection_key(x["validation"]))
    lock = {
        "schema_version": 1,
        "configuration": configs[0],
        "dataset_fingerprint": datasets.pop(),
        "entries": entries,
        "application_checkpoint_sha256": application["sha256"],
        "selection_basis": "validation Top-1, macro recall, then validation loss; never test",
    }
    write_json(output, lock)
    return {"release": output, "application_checkpoint_sha256": application["sha256"]}


def test_release(release, manifest, output, device="auto"):
    lock = read_json(release)
    report_path = Path(output)
    if report_path.exists():
        raise ValueError("Test report already exists; do not overwrite test evidence")
    runs = []
    for entry in lock["entries"]:
        if (
            sha256(entry["checkpoint"]) != entry["sha256"]
            or sha256(entry["calibration"]) != entry["calibration_sha256"]
        ):
            raise ValueError("Frozen release artifacts changed")
        logits, targets, rows, m, saved = collect(entry["checkpoint"], manifest, "test", device)
        if m["fingerprint"] != lock["dataset_fingerprint"]:
            raise ValueError("Test dataset differs from release lock")
        cal = read_json(entry["calibration"])
        runs.append(
            {
                "seed": entry["seed"],
                "checkpoint_sha256": entry["sha256"],
                "metrics": classification_metrics(logits, targets, m["labels"]),
                "rejection": rejection_metrics(
                    probabilities(logits, cal["temperature"]), targets, cal["threshold"]
                ),
                "ids": [r["video_id"] for r in rows],
            }
        )
    report = {
        "release_sha256": sha256(release),
        "dataset_fingerprint": m["fingerprint"],
        "runs": runs,
        "application_checkpoint_sha256": lock["application_checkpoint_sha256"],
        "summary": {
            key: {
                "mean": statistics.mean(r["metrics"][key] for r in runs),
                "sample_std": statistics.stdev(r["metrics"][key] for r in runs),
            }
            for key in ("top1", "top5", "macro_recall", "macro_f1")
        },
        "expected_samples": sum(r["split"] == "test" for r in m["samples"]),
        "actual_samples": len(rows),
        "training_excluded_ids": [
            r["video_id"]
            for r in m["samples"]
            if r["split"] == "train" and r.get("training_exclusion_reason")
        ],
        "protocol": "Official test membership; exact held-out duplicate training clips excluded; signer overlap disclosed in audit",
    }
    report["coverage_complete"] = report["expected_samples"] == report["actual_samples"]
    report["prd_targets_met"] = {
        "top1": report["summary"]["top1"]["mean"] >= 0.3,
        "top5": report["summary"]["top5"]["mean"] >= 0.55,
    }
    write_json(output, report)
    return {
        "output": output,
        "summary": report["summary"],
        "coverage_complete": report["coverage_complete"],
    }


def _write_artifact(checkpoint, calibration, output, metadata):
    checkpoint_digest = sha256(checkpoint)
    calibration_data = read_json(calibration)
    if calibration_data["checkpoint_sha256"] != checkpoint_digest:
        raise ValueError("Calibration does not belong to checkpoint")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("config", {}).get("stage") == "sanity":
        raise ValueError("Sanity checkpoints cannot be exported")
    if calibration_data["dataset_fingerprint"] != saved["dataset_fingerprint"]:
        raise ValueError("Calibration and checkpoint dataset differ")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Export destination must be empty")
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        k: saved[k]
        for k in (
            "schema_version",
            "model",
            "config",
            "labels",
            "preprocessing",
            "dataset_fingerprint",
        )
    }
    atomic_checkpoint(output / "model.pt", payload)
    write_json(output / "labels.json", saved["labels"])
    write_json(output / "calibration.json", calibration_data)
    write_json(
        output / "artifact.json",
        {
            "schema_version": 1,
            "model_version": checkpoint_digest[:12],
            "source_checkpoint_sha256": checkpoint_digest,
            **metadata,
            "checksums": {
                name: sha256(output / name)
                for name in ("model.pt", "labels.json", "calibration.json")
            },
        },
    )
    return {"artifact": str(output)}


def export_model(release, output):
    lock = read_json(release)
    entry = next(e for e in lock["entries"] if e["sha256"] == lock["application_checkpoint_sha256"])
    if (
        sha256(entry["checkpoint"]) != entry["sha256"]
        or sha256(entry["calibration"]) != entry["calibration_sha256"]
    ):
        raise ValueError("Frozen artifacts changed")
    return _write_artifact(
        entry["checkpoint"],
        entry["calibration"],
        output,
        {
            "release_sha256": sha256(release),
            "release_status": "final_three_seed_tested",
            "evaluation_scope": "Frozen three-seed release; official test evaluation complete",
        },
    )


def export_preview(checkpoint, calibration, output):
    """Export a validation-evaluated checkpoint while the final release is still training."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validation = saved.get("validation_metrics")
    if not validation:
        raise ValueError("Preview export requires recorded validation metrics")
    return _write_artifact(
        checkpoint,
        calibration,
        output,
        {
            "release_status": "provisional_validation",
            "evaluation_scope": "Validation-evaluated preview; final three-seed test evaluation pending",
            "validation_metrics": {
                key: validation.get(key)
                for key in ("top1", "top5", "macro_recall", "macro_f1", "loss")
            },
        },
    )
