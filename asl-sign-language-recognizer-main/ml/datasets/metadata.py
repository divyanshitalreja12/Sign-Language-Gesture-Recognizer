"""Pinned WLASL metadata and official split membership."""

import json
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from ..io import read_json, require_space, sha256, write_json

REVISION = "ac00e6be631c1a2a486621b65f202219f3964d6b"
BASE = f"https://raw.githubusercontent.com/dxli94/WLASL/{REVISION}/"
FILES = {
    "WLASL_v0.3.json": "start_kit/WLASL_v0.3.json",
    "nslt_100.json": "code/I3D/preprocess/nslt_100.json",
    "C-UDA-1.0.pdf": "start_kit/C-UDA-1.0.pdf",
}


def fetch_metadata(root):
    root = Path(root)
    dest = root / "metadata"
    dest.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, relative in FILES.items():
        path = dest / name
        url = BASE + relative
        if not path.exists():
            require_space(dest, 64 * 1024**2)
            with urlopen(url, timeout=30) as response:
                content = response.read(64 * 1024**2 + 1)
            if len(content) > 64 * 1024**2:
                raise ValueError("Metadata exceeds 64 MiB limit")
            if name.endswith(".json"):
                json.loads(content)
            tmp = path.with_suffix(path.suffix + ".partial")
            tmp.write_bytes(content)
            tmp.replace(path)
        sources[name] = {"url": url, "sha256": sha256(path)}
    provenance = {"revision": REVISION, "sources": sources}
    old = dest / "provenance.json"
    if old.exists() and read_json(old) != provenance:
        raise ValueError("Metadata changed since acquisition; use a new data directory.")
    write_json(old, provenance)
    labels, records = build_records(
        read_json(dest / "WLASL_v0.3.json"), read_json(dest / "nslt_100.json")
    )
    write_json(dest / "label_map.json", labels)
    write_json(dest / "records.json", records)
    return {
        "revision": REVISION,
        "classes": len(labels),
        "samples": len(records),
        "splits": dict(Counter(r["split"] for r in records)),
    }


def build_records(metadata, split, expected_classes=100):
    lookup = {}
    for group in metadata:
        for instance in group["instances"]:
            vid = instance["video_id"]
            if vid in lookup:
                raise ValueError(f"Duplicate metadata video_id: {vid}")
            lookup[vid] = (group["gloss"], instance)
    label_to_gloss = {}
    records = []
    for vid, entry in sorted(split.items()):
        if not vid.isdigit():
            raise ValueError(f"Unsafe video_id: {vid}")
        gloss, instance = lookup[vid]
        label = entry["action"][0]
        if label in label_to_gloss and label_to_gloss[label] != gloss:
            raise ValueError(f"Conflicting label {label}")
        label_to_gloss[label] = gloss
        subset = entry["subset"]
        if subset not in {"train", "val", "test"} or instance["split"] != subset:
            raise ValueError(f"Split mismatch for {vid}")
        records.append(
            {
                "video_id": vid,
                "label": label,
                "gloss": gloss,
                "split": subset,
                "signer_id": instance.get("signer_id"),
                "url": instance["url"],
                "source": instance.get("source"),
                "frame_start": instance["frame_start"],
                "frame_end": instance["frame_end"],
                "annotation_fps": instance.get("fps", 25),
                "bbox": instance.get("bbox"),
                "official_action": entry["action"],
            }
        )
    if set(label_to_gloss) != set(range(expected_classes)):
        raise ValueError(f"Expected contiguous {expected_classes} official class IDs")
    if len(set(label_to_gloss.values())) != expected_classes:
        raise ValueError("Multiple IDs map to the same gloss")
    return [label_to_gloss[i] for i in range(expected_classes)], records
