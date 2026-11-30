"""Decoded-video audit and split-safe training manifest generation."""

from collections import defaultdict
from pathlib import Path

from ..io import fingerprint, read_json, sha256, write_json
from .acquisition import locate, source_kind
from .metadata import REVISION


def cross_groups(rows, key):
    groups = defaultdict(list)
    for r in rows:
        value = r.get(key)
        if value is not None:
            groups[str(value)].append(r)
    return [
        {"key": k, "ids": [r["video_id"] for r in rs], "splits": sorted({r["split"] for r in rs})}
        for k, rs in groups.items()
        if len(rs) > 1 and len({r["split"] for r in rs}) > 1
    ]


def audit(root, videos=None, kind="pretrimmed", output="reports/dataset"):
    from ..video import inspect_video

    root, output = Path(root), Path(output)
    labels = read_json(root / "metadata/label_map.json")
    records = read_json(root / "metadata/records.json")
    log = read_json(root / "download_log.json") if (root / "download_log.json").exists() else {}
    mirror_log = read_json(root / "mirror_log.json") if (root / "mirror_log.json").exists() else {}
    archive_log = (
        read_json(root / "archive_log.json") if (root / "archive_log.json").exists() else {}
    )
    rows = []
    for idx, record in enumerate(records):
        row = dict(record)
        row.update(status="missing", exclusion_reason="Video unavailable", path=None)
        try:
            path = locate(videos, row["video_id"]) if videos else None
            mode = kind
            if path is None:
                path = locate(root / "downloads", row["video_id"])
                mode = source_kind(row["url"])
            if path is None:
                path = locate(root / "processed_mirror", row["video_id"])
                mode = "pretrimmed"
                if path:
                    row["acquisition"] = mirror_log.get(row["video_id"], {})
            if path is None:
                path = locate(root / "processed_archive", row["video_id"])
                mode = "pretrimmed"
                if path:
                    row["acquisition"] = archive_log.get(row["video_id"], {})
            if path:
                row.update(path=str(path.resolve()), kind=mode, sha256=sha256(path))
                row.update(inspect_video(path, row, mode))
                row.update(status="usable", exclusion_reason=None)
            elif row["video_id"] in log:
                row["exclusion_reason"] = log[row["video_id"]].get("error", "Video unavailable")
        except Exception as exc:
            row.update(status="corrupt", exclusion_reason=str(exc))
        rows.append(row)
        if (idx + 1) % 250 == 0:
            print(f"Audited {idx + 1}/{len(records)}", flush=True)
    # Keep official membership intact. Exclude only train copies of byte-identical
    # held-out footage, explicitly, rather than leaking validation/test inputs.
    heldout_hashes = defaultdict(list)
    for row in rows:
        if row["status"] == "usable" and row["split"] in {"val", "test"}:
            heldout_hashes[row["sha256"]].append(row["video_id"])
    exclusions = []
    for row in rows:
        row["training_eligible"] = row["status"] == "usable" and row["split"] == "train"
        if row["training_eligible"] and row["sha256"] in heldout_hashes:
            row["training_eligible"] = False
            row["training_exclusion_reason"] = (
                "Byte-identical footage exists in an official held-out partition"
            )
            exclusions.append(
                {
                    "video_id": row["video_id"],
                    "reason": row["training_exclusion_reason"],
                    "matching_heldout_ids": heldout_hashes[row["sha256"]],
                }
            )
    signatures = [
        {
            k: r.get(k)
            for k in (
                "video_id",
                "label",
                "split",
                "sha256",
                "kind",
                "status",
                "frame_start",
                "frame_end",
                "annotation_fps",
                "training_eligible",
            )
        }
        for r in rows
    ]
    manifest = {
        "schema_version": 1,
        "labels": labels,
        "revision": REVISION,
        "fingerprint": fingerprint(signatures),
        "samples": rows,
        "provenance": read_json(root / "metadata/provenance.json"),
    }
    if (root / "metadata/mirror_provenance.json").exists():
        manifest["mirror_provenance"] = read_json(root / "metadata/mirror_provenance.json")
    if (root / "metadata/archive_provenance.json").exists():
        manifest["archive_provenance"] = read_json(root / "metadata/archive_provenance.json")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", manifest)
    usable = [r for r in rows if r["status"] == "usable"]
    split_counts = {}
    for split in ("train", "val", "test"):
        subset = [r for r in rows if r["split"] == split]
        split_counts[split] = {
            "expected": len(subset),
            "available": sum(r["path"] is not None for r in subset),
            **{s: sum(r["status"] == s for r in subset) for s in ("usable", "missing", "corrupt")},
        }
    classes = [
        {
            "label": i,
            "gloss": gloss,
            "splits": {
                s: {
                    "expected": sum(r["label"] == i and r["split"] == s for r in rows),
                    "usable": sum(r["label"] == i and r["split"] == s for r in usable),
                }
                for s in ("train", "val", "test")
            },
        }
        for i, gloss in enumerate(labels)
    ]
    training_labels = {r["label"] for r in rows if r["training_eligible"]}
    missing_classes = [c["gloss"] for c in classes if c["label"] not in training_labels]
    report = {
        "fingerprint": manifest["fingerprint"],
        "classes": classes,
        "counts": split_counts,
        "missing_training_classes": missing_classes,
        "full_training_ready": not missing_classes,
        "evaluation_complete": all(
            split_counts[s]["usable"] == split_counts[s]["expected"] for s in ("val", "test")
        ),
        "exact_duplicates_cross_split": cross_groups(usable, "sha256"),
        "potential_content_duplicates_cross_split": cross_groups(usable, "content_hash"),
        "source_overlap_cross_split": cross_groups(rows, "url"),
        "signer_overlap_cross_split": cross_groups(rows, "signer_id"),
        "missing_signer_metadata": [r["video_id"] for r in rows if r.get("signer_id") is None],
        "training_exclusions": exclusions,
        "training_eligible_count": sum(r["training_eligible"] for r in rows),
        "training_eligible_ids": [r["video_id"] for r in rows if r["training_eligible"]],
        "usable_ids": {
            s: [r["video_id"] for r in usable if r["split"] == s] for s in ("train", "val", "test")
        },
        "protocol": "Official WLASL split assignments; exact held-out duplicates excluded from training and disclosed; signer independence is not asserted.",
    }
    write_json(output / "audit.json", report)
    write_json(output / "training_exclusions.json", exclusions)
    lines = [
        "# WLASL-100 dataset audit",
        "",
        report["protocol"],
        "",
        "| Split | Expected | Usable | Missing | Corrupt |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, c in split_counts.items():
        lines.append(f"| {s} | {c['expected']} | {c['usable']} | {c['missing']} | {c['corrupt']} |")
    lines += [
        "",
        f"Full training ready: **{report['full_training_ready']}**.",
        f"Evaluation coverage complete: **{report['evaluation_complete']}**.",
        f"Missing training classes: {', '.join(missing_classes) or 'none'}.",
        "",
        f"Eligible training clips: **{report['training_eligible_count']}**; explicit duplicate exclusions: **{len(exclusions)}**.",
        f"Cross-split exact duplicate groups: {len(report['exact_duplicates_cross_split'])}.",
        f"Cross-split content-hash candidates: {len(report['potential_content_duplicates_cross_split'])}.",
        f"Cross-split signer groups: {len(report['signer_overlap_cross_split'])}.",
        "",
        "Every expected sample and exclusion reason is recorded in manifest.json.",
        "Content hashes are screening candidates, not proof of duplicate signing.",
    ]
    (output / "audit.md").write_text("\n".join(lines) + "\n")
    return {
        "counts": split_counts,
        "full_training_ready": not missing_classes,
        "manifest": str(output / "manifest.json"),
    }
