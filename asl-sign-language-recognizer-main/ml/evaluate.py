"""Validation-only calibration, frozen test releases, and real prediction artifacts."""
import csv
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from .io import fingerprint, load_manifest, read_json, sha256, write_json
from .metrics import classification_metrics, choose_threshold, probabilities, rejection_metrics, selection_key
from .model import CNNLSTM, choose_device
from .train import ClipInputs, atomic_checkpoint, evaluate_rows, usable_rows
from .video import PREPROCESS, inspect_video, read_clip


def load_checkpoint(checkpoint, device="auto"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("schema_version") != 1 or saved.get("preprocessing") != PREPROCESS:
        raise ValueError("Unsupported checkpoint/preprocessing version")
    if len(set(saved["labels"])) != len(saved["labels"]):
        raise ValueError("Invalid vocabulary")
    selected, note = choose_device(device)
    model = CNNLSTM(len(saved["labels"]), pretrained=False).to(selected)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval(), saved, selected, note


def collect(checkpoint, manifest, split="val", device="auto"):
    manifest = load_manifest(manifest)
    model, saved, selected, _ = load_checkpoint(checkpoint, device)
    if saved["config"]["stage"] == "sanity":
        raise ValueError("Sanity checkpoints cannot produce benchmark results")
    if saved["dataset_fingerprint"] != manifest["fingerprint"] or saved["labels"] != manifest["labels"]:
        raise ValueError("Checkpoint and dataset provenance mismatch")
    rows = usable_rows(manifest, split)
    for row in rows:
        if sha256(row["path"]) != row["sha256"]:
            raise ValueError(f"Video changed after audit: {row['video_id']}")
    inputs = ClipInputs(model, manifest, saved["config"]["frames"], selected, saved["config"]["seed"])
    logits, targets = evaluate_rows(model, inputs, rows)
    return logits, targets, rows, manifest, saved


def evaluate(checkpoint, manifest, output, device="auto"):
    logits, targets, rows, m, saved = collect(checkpoint, manifest, "val", device)
    report = {"split": "val", "checkpoint_sha256": sha256(checkpoint),
              "dataset_fingerprint": m["fingerprint"], "ids": [r["video_id"] for r in rows],
              "metrics": classification_metrics(logits, targets, m["labels"]),
              "expected_samples": sum(r["split"] == "val" for r in m["samples"])}
    report["coverage_complete"] = len(rows) == report["expected_samples"]
    write_json(output, report)
    return {"output": output, "top1": report["metrics"]["top1"], "coverage_complete": report["coverage_complete"]}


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
            threshold_logits, threshold_targets = webcam_logits(model, saved, selected, calibration_rows)
            threshold_source = "webcam calibration participants"
            webcam_fingerprint = webcam["fingerprint"]
            calibration_signers = sorted({r["signer_id"] for r in calibration_rows})
    result = {"schema_version": 1, "temperature": temperature,
              **choose_threshold(probabilities(threshold_logits, temperature), threshold_targets),
              "checkpoint_sha256": sha256(checkpoint), "dataset_fingerprint": m["fingerprint"],
              "temperature_source": "WLASL validation", "threshold_source": threshold_source,
              "validation_ids": [r["video_id"] for r in rows],
              "webcam_fingerprint": webcam_fingerprint, "calibration_signers": calibration_signers}
    write_json(output, result)
    return result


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
        if cal["checkpoint_sha256"] != digest or cal["dataset_fingerprint"] != saved["dataset_fingerprint"]:
            raise ValueError("Calibration does not belong to checkpoint/dataset")
        configuration = {k: v for k, v in saved["config"].items() if k not in {"seed", "device"}}
        configs.append(configuration)
        seeds.add(saved["config"]["seed"])
        datasets.add(saved["dataset_fingerprint"])
        labels.append(saved["labels"])
        entries.append({"checkpoint": str(Path(checkpoint).resolve()), "sha256": digest,
                        "calibration": str(Path(calibration).resolve()), "calibration_sha256": sha256(calibration),
                        "seed": saved["config"]["seed"], "validation": saved["validation_metrics"]})
    if seeds != {17, 42, 123} or len(datasets) != 1 or any(c != configs[0] for c in configs):
        raise ValueError("Release requires seeds 17/42/123, one configuration, and one dataset")
    if any(label != labels[0] for label in labels):
        raise ValueError("Release vocabularies differ")
    application = max(entries, key=lambda x: selection_key(x["validation"]))
    lock = {"schema_version": 1, "configuration": configs[0], "dataset_fingerprint": datasets.pop(),
            "entries": entries, "application_checkpoint_sha256": application["sha256"],
            "selection_basis": "validation Top-1, macro recall, then validation loss; never test"}
    write_json(output, lock)
    return {"release": output, "application_checkpoint_sha256": application["sha256"]}


def test_release(release, manifest, output, device="auto"):
    lock = read_json(release)
    report_path = Path(output)
    if report_path.exists():
        raise ValueError("Test report already exists; do not overwrite test evidence")
    runs = []
    for entry in lock["entries"]:
        if sha256(entry["checkpoint"]) != entry["sha256"] or sha256(entry["calibration"]) != entry["calibration_sha256"]:
            raise ValueError("Frozen release artifacts changed")
        logits, targets, rows, m, saved = collect(entry["checkpoint"], manifest, "test", device)
        if m["fingerprint"] != lock["dataset_fingerprint"]:
            raise ValueError("Test dataset differs from release lock")
        cal = read_json(entry["calibration"])
        runs.append({"seed": entry["seed"], "checkpoint_sha256": entry["sha256"],
                     "metrics": classification_metrics(logits, targets, m["labels"]),
                     "rejection": rejection_metrics(probabilities(logits, cal["temperature"]), targets, cal["threshold"]),
                     "ids": [r["video_id"] for r in rows]})
    report = {"release_sha256": sha256(release), "dataset_fingerprint": m["fingerprint"], "runs": runs,
              "application_checkpoint_sha256": lock["application_checkpoint_sha256"],
              "summary": {key: {"mean": statistics.mean(r["metrics"][key] for r in runs),
                                "sample_std": statistics.stdev(r["metrics"][key] for r in runs)}
                          for key in ("top1", "top5", "macro_recall", "macro_f1")},
              "expected_samples": sum(r["split"] == "test" for r in m["samples"]),
              "actual_samples": len(rows),
              "training_excluded_ids": [r["video_id"] for r in m["samples"]
                                        if r["split"] == "train" and r.get("training_exclusion_reason")],
              "protocol": "Official test membership; exact held-out duplicate training clips excluded; signer overlap disclosed in audit"}
    report["coverage_complete"] = report["expected_samples"] == report["actual_samples"]
    report["prd_targets_met"] = {"top1": report["summary"]["top1"]["mean"] >= 0.3,
                                 "top5": report["summary"]["top5"]["mean"] >= 0.55}
    write_json(output, report)
    return {"output": output, "summary": report["summary"], "coverage_complete": report["coverage_complete"]}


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
    payload = {k: saved[k] for k in ("schema_version", "model", "config", "labels", "preprocessing", "dataset_fingerprint")}
    atomic_checkpoint(output / "model.pt", payload)
    write_json(output / "labels.json", saved["labels"])
    write_json(output / "calibration.json", calibration_data)
    write_json(output / "artifact.json", {"schema_version": 1, "model_version": checkpoint_digest[:12],
                "source_checkpoint_sha256": checkpoint_digest, **metadata,
                "checksums": {name: sha256(output / name) for name in ("model.pt", "labels.json", "calibration.json")}})
    return {"artifact": str(output)}


def export_model(release, output):
    lock = read_json(release)
    entry = next(e for e in lock["entries"] if e["sha256"] == lock["application_checkpoint_sha256"])
    if sha256(entry["checkpoint"]) != entry["sha256"] or sha256(entry["calibration"]) != entry["calibration_sha256"]:
        raise ValueError("Frozen artifacts changed")
    return _write_artifact(entry["checkpoint"], entry["calibration"], output, {
        "release_sha256": sha256(release),
        "release_status": "final_three_seed_tested",
        "evaluation_scope": "Frozen three-seed release; official test evaluation complete",
    })


def export_preview(checkpoint, calibration, output):
    """Export a validation-evaluated checkpoint while the final release is still training."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    validation = saved.get("validation_metrics")
    if not validation:
        raise ValueError("Preview export requires recorded validation metrics")
    return _write_artifact(checkpoint, calibration, output, {
        "release_status": "provisional_validation",
        "evaluation_scope": "Validation-evaluated preview; final three-seed test evaluation pending",
        "validation_metrics": {key: validation.get(key) for key in ("top1", "top5", "macro_recall", "macro_f1", "loss")},
    })


def load_artifact(artifact, device="auto"):
    root = Path(artifact)
    meta = read_json(root / "artifact.json")
    if meta.get("schema_version") != 1 or set(meta["checksums"]) != {"model.pt", "labels.json", "calibration.json"}:
        raise ValueError("Artifact checksum manifest is incomplete or incompatible")
    for name, digest in meta["checksums"].items():
        if name not in {"model.pt", "labels.json", "calibration.json"} or sha256(root / name) != digest:
            raise ValueError("Artifact checksum/name mismatch")
    model, saved, selected, note = load_checkpoint(root / "model.pt", device)
    labels, cal = read_json(root / "labels.json"), read_json(root / "calibration.json")
    if labels != saved["labels"] or cal["checkpoint_sha256"] != meta["source_checkpoint_sha256"]:
        raise ValueError("Artifact vocabulary/calibration mismatch")
    if cal["dataset_fingerprint"] != saved["dataset_fingerprint"]:
        raise ValueError("Artifact calibration dataset mismatch")
    if (not np.isfinite(cal["temperature"]) or cal["temperature"] <= 0
            or not np.isfinite(cal["threshold"]) or not 0 <= cal["threshold"] <= 1):
        raise ValueError("Invalid artifact calibration values")
    return model, saved, selected, note, meta, cal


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
    return {"rejected": rejected, "threshold": cal["threshold"], "top1": None if rejected else top5[0],
            "top5": top5, "latency_ms": elapsed, "model_version": meta["model_version"],
            "device": str(selected), "device_note": note, "threshold_status": cal["threshold_status"]}


def benchmark(artifact, video, output, repeats=10):
    if repeats < 3:
        raise ValueError("Latency benchmarking requires at least three repetitions")
    torch.set_num_threads(4)
    results = {}
    for device in (["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]):
        try:
            model, saved, selected, note, meta, cal = load_artifact(artifact, device)
        except RuntimeError as exc:
            results[device] = {"unavailable": str(exc)}
            continue
        measurements = []
        for i in range(repeats + 2):
            start = time.monotonic()
            clip = torch.from_numpy(read_clip(video, saved["config"]["frames"])).unsqueeze(0).to(selected)
            with torch.no_grad():
                probabilities(model(clip).cpu().numpy(), cal["temperature"])
            if i >= 2:
                measurements.append((time.monotonic() - start) * 1000)
        results[device] = {"median_ms": float(np.median(measurements)),
                           "p95_ms": float(np.percentile(measurements, 95)), "repeats": repeats,
                           "includes": "decode, preprocess, device transfer, inference and softmax; excludes startup",
                           "samples_ms": measurements, "median_under_3s": bool(np.median(measurements) < 3000)}
    report = {"artifact_sha256": sha256(Path(artifact) / "artifact.json"),
              "video_sha256": sha256(video), "devices": results}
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
            row = {**item, "path": str(path.resolve()), "label": -1 if negative else labels.index(item["gloss"]),
                   "kind": "pretrimmed", "sha256": sha256(path)}
            row.update(inspect_video(path, {}, "pretrimmed"))
            rows.append(row)
    result = {"schema_version": 1, "labels": labels, "samples": rows, "fingerprint": fingerprint(rows)}
    validate_webcam_value(result, labels)
    write_json(output, result)
    return {"output": output, "clips": len(rows), "classes": len({r["label"] for r in rows if r["label"] >= 0}),
            "signers": len({r["signer_id"] for r in rows})}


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
            clip = torch.from_numpy(read_clip(row["path"], saved["config"]["frames"])).unsqueeze(0).to(device)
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
        raise ValueError("Webcam evaluation needs at least one correctly labeled in-vocabulary clip")
    per_signer = {}
    for signer in sorted({r["signer_id"] for r in rows}):
        mask = np.array([r["signer_id"] == signer for r in rows]) & known
        if mask.any():
            per_signer[signer] = classification_metrics(logits[mask], targets[mask], saved["labels"])
    accuracies = [v["top1"] for v in per_signer.values()]
    report = {"checkpoint_sha256": sha256(checkpoint), "webcam_fingerprint": webcam["fingerprint"],
              "metrics": classification_metrics(logits[known], targets[known], saved["labels"]),
              "per_signer": per_signer, "signer_macro_top1": statistics.mean(accuracies),
              "signer_top1_range": [min(accuracies), max(accuracies)],
              "clips": len(rows), "classes": len(set(targets[known].tolist())),
              "signers": len(per_signer), "sessions": len({(r["signer_id"], r["session_id"]) for r in rows}),
              "ids": [r["video_id"] for r in rows],
              "rejection": rejection_metrics(probabilities(logits, cal["temperature"]), targets, cal["threshold"]),
              "scope": "Only the listed held-out participants and observed classes; no extrapolation"}
    write_json(output, report)
    return {"output": output, "top1": report["metrics"]["top1"], "clips": len(rows), "classes": report["classes"]}
