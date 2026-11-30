"""Validation metrics, calibration, and held-out webcam diagnostics."""

import csv
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from ..inference.artifacts import load_artifact, load_checkpoint
from ..io import fingerprint, load_manifest, read_json, sha256, write_json
from ..metrics import choose_threshold, classification_metrics, probabilities, rejection_metrics
from ..video import inspect_video, read_clip
from .training import ClipInputs, evaluate_rows, usable_rows


def collect(checkpoint, manifest, split="val", device="auto"):
    manifest = load_manifest(manifest)
    model, saved, selected, _ = load_checkpoint(checkpoint, device)
    if saved["config"]["stage"] == "sanity":
        raise ValueError("Sanity checkpoints cannot produce benchmark results")
    if (
        saved["dataset_fingerprint"] != manifest["fingerprint"]
        or saved["labels"] != manifest["labels"]
    ):
        raise ValueError("Checkpoint and dataset provenance mismatch")
    rows = usable_rows(manifest, split)
    for row in rows:
        if sha256(row["path"]) != row["sha256"]:
            raise ValueError(f"Video changed after audit: {row['video_id']}")
    inputs = ClipInputs(
        model, manifest, saved["config"]["frames"], selected, saved["config"]["seed"]
    )
    logits, targets = evaluate_rows(model, inputs, rows)
    return logits, targets, rows, manifest, saved


def evaluate(checkpoint, manifest, output, device="auto"):
    logits, targets, rows, m, saved = collect(checkpoint, manifest, "val", device)
    report = {
        "split": "val",
        "checkpoint_sha256": sha256(checkpoint),
        "dataset_fingerprint": m["fingerprint"],
        "ids": [r["video_id"] for r in rows],
        "metrics": classification_metrics(logits, targets, m["labels"]),
        "expected_samples": sum(r["split"] == "val" for r in m["samples"]),
    }
    report["coverage_complete"] = len(rows) == report["expected_samples"]
    write_json(output, report)
    return {
        "output": output,
        "top1": report["metrics"]["top1"],
        "coverage_complete": report["coverage_complete"],
    }


def fit_temperature(logits, targets):
    values = torch.tensor(logits, dtype=torch.float64)
    labels = torch.tensor(targets, dtype=torch.long)
    log_temp = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(values / log_temp.clamp(-3, 3).exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temp.detach().clamp(-3, 3).exp())


def calibrate(checkpoint, manifest, output, device="auto", webcam_manifest=None):
    logits, targets, rows, m, saved = collect(checkpoint, manifest, "val", device)
    temperature = fit_temperature(logits, targets)
    threshold_logits, threshold_targets = logits, targets
    threshold_source = "WLASL validation"
    webcam_fingerprint = None
    calibration_signers = []
    if webcam_manifest:
        webcam = validate_webcam(webcam_manifest, saved["labels"])
        calibration_rows = [r for r in webcam["samples"] if r["role"] == "calibration"]
        if calibration_rows:
            model, _, selected, _ = load_checkpoint(checkpoint, device)
            threshold_logits, threshold_targets = webcam_logits(
                model, saved, selected, calibration_rows
            )
            threshold_source = "webcam calibration participants"
            webcam_fingerprint = webcam["fingerprint"]
            calibration_signers = sorted({r["signer_id"] for r in calibration_rows})
    result = {
        "schema_version": 1,
        "temperature": temperature,
        **choose_threshold(probabilities(threshold_logits, temperature), threshold_targets),
        "checkpoint_sha256": sha256(checkpoint),
        "dataset_fingerprint": m["fingerprint"],
        "temperature_source": "WLASL validation",
        "threshold_source": threshold_source,
        "validation_ids": [r["video_id"] for r in rows],
        "webcam_fingerprint": webcam_fingerprint,
        "calibration_signers": calibration_signers,
    }
    write_json(output, result)
    return result


def predict(artifact, video, device="auto"):
    model, saved, selected, note, meta, cal = load_artifact(artifact, device)
    labels = saved["labels"]
    start = time.monotonic()
    clip = torch.from_numpy(read_clip(video, saved["config"]["frames"])).unsqueeze(0).to(selected)
    with torch.no_grad():
        p = probabilities(model(clip).cpu().numpy(), cal["temperature"])[0]
    elapsed = (time.monotonic() - start) * 1000
    ranking = np.argsort(-p, kind="stable")[:5]
    top5 = [{"gloss": labels[i], "score": float(p[i])} for i in ranking]
    rejected = top5[0]["score"] < cal["threshold"]
    return {
        "rejected": rejected,
        "threshold": cal["threshold"],
        "top1": None if rejected else top5[0],
        "top5": top5,
        "latency_ms": elapsed,
        "model_version": meta["model_version"],
        "device": str(selected),
        "device_note": note,
        "threshold_status": cal["threshold_status"],
    }


def benchmark(artifact, video, output, repeats=10):
    if repeats < 3:
        raise ValueError("Latency benchmarking requires at least three repetitions")
    torch.set_num_threads(4)
    results = {}
    for device in ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]:
        try:
            model, saved, selected, note, meta, cal = load_artifact(artifact, device)
        except RuntimeError as exc:
            results[device] = {"unavailable": str(exc)}
            continue
        measurements = []
        for i in range(repeats + 2):
            start = time.monotonic()
            clip = (
                torch.from_numpy(read_clip(video, saved["config"]["frames"]))
                .unsqueeze(0)
                .to(selected)
            )
            with torch.no_grad():
                probabilities(model(clip).cpu().numpy(), cal["temperature"])
            if i >= 2:
                measurements.append((time.monotonic() - start) * 1000)
        results[device] = {
            "median_ms": float(np.median(measurements)),
            "p95_ms": float(np.percentile(measurements, 95)),
            "repeats": repeats,
            "includes": "decode, preprocess, device transfer, inference and softmax; excludes startup",
            "samples_ms": measurements,
            "median_under_3s": bool(np.median(measurements) < 3000),
        }
    report = {
        "artifact_sha256": sha256(Path(artifact) / "artifact.json"),
        "video_sha256": sha256(video),
        "devices": results,
    }
    write_json(output, report)
    return report


def webcam_audit(csv_path, labels_path, output):
    labels = read_json(labels_path)
    rows = []
    with open(csv_path, newline="") as f:
        for item in csv.DictReader(f):
            if item["verified"].lower() != "true":
                raise ValueError(f"Unverified webcam label: {item['video_id']}")
            if item["role"] not in {"calibration", "test"}:
                raise ValueError("Webcam roles must be calibration or test; no training data")
            if not item["signer_id"] or not item["session_id"]:
                raise ValueError("Signer and session IDs are required")
            negative = item["gloss"] == "__negative__"
            path = Path(item["path"])
            if not path.is_absolute():
                path = Path(csv_path).resolve().parent / path
            row = {
                **item,
                "path": str(path.resolve()),
                "label": -1 if negative else labels.index(item["gloss"]),
                "kind": "pretrimmed",
                "sha256": sha256(path),
            }
            row.update(inspect_video(path, {}, "pretrimmed"))
            rows.append(row)
    result = {
        "schema_version": 1,
        "labels": labels,
        "samples": rows,
        "fingerprint": fingerprint(rows),
    }
    validate_webcam_value(result, labels)
    write_json(output, result)
    return {
        "output": output,
        "clips": len(rows),
        "classes": len({r["label"] for r in rows if r["label"] >= 0}),
        "signers": len({r["signer_id"] for r in rows}),
    }


def validate_webcam(path, labels):
    webcam = read_json(path)
    return validate_webcam_value(webcam, labels)


def validate_webcam_value(webcam, labels):
    if webcam["labels"] != labels or webcam["fingerprint"] != fingerprint(webcam["samples"]):
        raise ValueError("Webcam vocabulary/fingerprint mismatch")
    rows = webcam["samples"]
    if not rows or len({r["video_id"] for r in rows}) != len(rows):
        raise ValueError("Webcam IDs must be nonempty and unique")
    for row in rows:
        if row["role"] not in {"calibration", "test"}:
            raise ValueError("Invalid webcam role")
    cal = [r for r in rows if r["role"] == "calibration"]
    test = [r for r in rows if r["role"] == "test"]
    if {r["signer_id"] for r in cal} & {r["signer_id"] for r in test}:
        raise ValueError("Webcam calibration and test signers must be disjoint")
    if {r["sha256"] for r in cal} & {r["sha256"] for r in test}:
        raise ValueError("Duplicate webcam videos across calibration and test")
    return webcam


def webcam_logits(model, saved, device, rows):
    logits = []
    with torch.no_grad():
        for row in rows:
            if sha256(row["path"]) != row["sha256"]:
                raise ValueError("Webcam clip changed after audit")
            clip = (
                torch.from_numpy(read_clip(row["path"], saved["config"]["frames"]))
                .unsqueeze(0)
                .to(device)
            )
            logits.append(model(clip).cpu().numpy()[0])
    if not logits:
        raise ValueError("No webcam clips for the requested role")
    return np.array(logits), np.array([r["label"] for r in rows])


def evaluate_webcam(checkpoint, calibration, webcam_manifest, output, device="auto"):
    model, saved, selected, _ = load_checkpoint(checkpoint, device)
    if saved["config"]["stage"] == "sanity":
        raise ValueError("A sanity checkpoint cannot establish webcam recognition accuracy")
    cal = read_json(calibration)
    if cal["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Wrong checkpoint calibration")
    webcam = validate_webcam(webcam_manifest, saved["labels"])
    if cal.get("webcam_fingerprint") and cal["webcam_fingerprint"] != webcam["fingerprint"]:
        raise ValueError("Webcam dataset differs from calibration manifest")
    rows = [r for r in webcam["samples"] if r["role"] == "test"]
    if {r["signer_id"] for r in rows} & set(cal.get("calibration_signers", [])):
        raise ValueError("Previously calibrated signer cannot be evaluated as held-out")
    logits, targets = webcam_logits(model, saved, selected, rows)
    known = targets >= 0
    if not known.any():
        raise ValueError(
            "Webcam evaluation needs at least one correctly labeled in-vocabulary clip"
        )
    per_signer = {}
    for signer in sorted({r["signer_id"] for r in rows}):
        mask = np.array([r["signer_id"] == signer for r in rows]) & known
        if mask.any():
            per_signer[signer] = classification_metrics(
                logits[mask], targets[mask], saved["labels"]
            )
    accuracies = [v["top1"] for v in per_signer.values()]
    report = {
        "checkpoint_sha256": sha256(checkpoint),
        "webcam_fingerprint": webcam["fingerprint"],
        "metrics": classification_metrics(logits[known], targets[known], saved["labels"]),
        "per_signer": per_signer,
        "signer_macro_top1": statistics.mean(accuracies),
        "signer_top1_range": [min(accuracies), max(accuracies)],
        "clips": len(rows),
        "classes": len(set(targets[known].tolist())),
        "signers": len(per_signer),
        "sessions": len({(r["signer_id"], r["session_id"]) for r in rows}),
        "ids": [r["video_id"] for r in rows],
        "rejection": rejection_metrics(
            probabilities(logits, cal["temperature"]), targets, cal["threshold"]
        ),
        "scope": "Only the listed held-out participants and observed classes; no extrapolation",
    }
    write_json(output, report)
    return {
        "output": output,
        "top1": report["metrics"]["top1"],
        "clips": len(rows),
        "classes": report["classes"],
    }
