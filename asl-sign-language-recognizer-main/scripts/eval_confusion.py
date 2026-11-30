#!/usr/bin/env python3
"""Per-class accuracy and confusion matrix reporter.

Usage:
    .venv/bin/python scripts/eval_confusion.py \
        --checkpoint artifacts/experiments/finetune-16-seed17/best.pt \
        --manifest   reports/dataset/manifest.json \
        --output     reports/confusion

Outputs:
    reports/confusion/per_class.json  – per-class precision / recall / f1
    reports/confusion/top_errors.txt  – 10 worst-performing glosses
    reports/confusion/matrix.csv      – full NxN confusion matrix (TSV)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ml.io import load_manifest
from ml.model import CNNLSTM, choose_device
from ml.train import ClipInputs, evaluate_rows, usable_rows


def main():
    parser = argparse.ArgumentParser(description="Per-class confusion matrix reporter")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt checkpoint")
    parser.add_argument("--manifest", default="reports/dataset/manifest.json")
    parser.add_argument("--output", default="reports/confusion")
    parser.add_argument(
        "--split",
        default="val",
        choices=["val", "test"],
        help="Which split to evaluate on (default: val)",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {checkpoint_path}", flush=True)
    saved = torch.load(checkpoint_path, map_location="cpu")
    labels = saved["labels"]
    num_classes = len(labels)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    if "model_state" in saved:
        # Landmark model
        from torch.utils.data import DataLoader

        from ml.landmark_model import LandmarkClassifier
        from ml.landmark_train import LandmarkDataset

        print(f"Detected Landmark Spatial-Temporal Model. Using device: {device}", flush=True)
        in_features = saved.get("in_features", 705)
        model = LandmarkClassifier(in_features=in_features, num_classes=num_classes).to(device)
        model.load_state_dict(saved["model_state"])
        model.eval()

        manifest = load_manifest(args.manifest)
        cached_ids = {p.stem for p in Path("data/landmarks").glob("*.npy")}
        rows = [
            s
            for s in manifest["samples"]
            if s["split"] == args.split and s["video_id"] in cached_ids
        ]
        if not rows:
            raise ValueError(f"No usable landmark samples in split '{args.split}'")

        print(f"Evaluating {len(rows)} clips from the '{args.split}' split …", flush=True)
        ds = LandmarkDataset(rows, landmark_dir="data/landmarks", augment=False)
        loader = DataLoader(ds, batch_size=32, shuffle=False)

        all_logits, all_targets = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                logits = model(x)
                all_logits.append(logits.cpu().numpy())
                all_targets.append(y.numpy())
        logits = np.concatenate(all_logits)
        targets = np.concatenate(all_targets)
    else:
        # Old CNN-LSTM model
        config = saved["config"]
        _, note = choose_device(config.get("device", "auto"))
        print(note, flush=True)

        model = CNNLSTM(num_classes, pretrained=False, fine_tune=config["stage"] == "finetune").to(
            device
        )
        model.load_state_dict(saved["model"])
        model.eval()

        manifest = load_manifest(args.manifest)
        inputs = ClipInputs(model, manifest, config["frames"], device, config["seed"])

        rows = usable_rows(manifest, args.split)
        if not rows:
            raise ValueError(f"No usable rows in split '{args.split}'")

        print(f"Evaluating {len(rows)} clips from the '{args.split}' split …", flush=True)
        logits, targets = evaluate_rows(model, inputs, rows, batch_size=config["batch_size"])

    # ── Metrics ─────────────────────────────────────────────────────────────
    predictions = np.argmax(logits, axis=1)
    top1 = float(np.mean(predictions == targets))
    top5_mask = (np.argsort(-logits, axis=1)[:, : min(5, num_classes)] == targets[:, None]).any(
        axis=1
    )
    top5 = float(top5_mask.mean())
    print(f"\n  Overall Top-1: {top1:.1%}   Top-5: {top5:.1%}\n")

    # Confusion matrix
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(targets, predictions):
        matrix[t, p] += 1

    support = matrix.sum(axis=1)
    tp = matrix.diagonal()
    recall = np.where(support > 0, tp / support, 0.0)
    predicted_count = matrix.sum(axis=0)
    precision = np.where(predicted_count > 0, tp / predicted_count, 0.0)
    f1 = np.where((precision + recall) > 0, 2 * precision * recall / (precision + recall), 0.0)

    # ── Per-class JSON ───────────────────────────────────────────────────────
    per_class = [
        {
            "label": i,
            "gloss": labels[i],
            "support": int(support[i]),
            "correct": int(tp[i]),
            "recall": round(float(recall[i]), 4) if support[i] else None,
            "precision": round(float(precision[i]), 4),
            "f1": round(float(f1[i]), 4) if support[i] else None,
            "top_confusions": [
                {"predicted_as": labels[j], "count": int(matrix[i, j])}
                for j in np.argsort(-matrix[i])[:5]
                if j != i and matrix[i, j] > 0
            ],
        }
        for i in range(num_classes)
    ]
    with open(output / "per_class.json", "w") as fh:
        json.dump(
            {"overall_top1": top1, "overall_top5": top5, "split": args.split, "classes": per_class},
            fh,
            indent=2,
        )

    # ── Human-readable worst performers ──────────────────────────────────────
    present = [c for c in per_class if c["support"] and c["support"] > 0]
    worst = sorted(present, key=lambda c: c["recall"] or 0.0)[:15]
    lines = [
        f"{'Gloss':<20} {'Support':>7} {'Correct':>7} {'Recall':>7} {'Top confusions'}",
        "-" * 80,
    ]
    for c in worst:
        confusions = ", ".join(f"{x['predicted_as']}×{x['count']}" for x in c["top_confusions"][:3])
        lines.append(
            f"{c['gloss']:<20} {c['support']:>7} {c['correct']:>7} "
            f"{(c['recall'] or 0):.1%}   {confusions}"
        )
    report_text = "\n".join(lines)
    print("\n── Worst-performing glosses ──────────────────────────────────────────")
    print(report_text)
    (output / "top_errors.txt").write_text(report_text + "\n")

    # ── Confusion matrix CSV ─────────────────────────────────────────────────
    header = "\t".join([""] + labels)
    rows_csv = [header]
    for i, row_vals in enumerate(matrix.tolist()):
        rows_csv.append(labels[i] + "\t" + "\t".join(map(str, row_vals)))
    (output / "matrix.tsv").write_text("\n".join(rows_csv) + "\n")

    print(f"\nOutputs written to: {output}/")
    print("  per_class.json  – full per-class metrics")
    print("  top_errors.txt  – 15 hardest glosses")
    print("  matrix.tsv      – full confusion matrix (open in Excel/Numbers)")


if __name__ == "__main__":
    main()
