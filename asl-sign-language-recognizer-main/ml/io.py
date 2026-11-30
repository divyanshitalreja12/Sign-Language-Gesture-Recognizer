"""Small, atomic persistence helpers; no ML imports required."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        temp = f.name
    os.replace(temp, path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_space(directory, incoming=0, floor=4 * 1024**3):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(directory).free - incoming < floor:
        raise OSError("Acquisition paused: the 4 GiB free-space reserve would be crossed.")


def load_manifest(path):
    m = read_json(path)
    rows = m["samples"]
    if len({r["video_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate video IDs in manifest")
    for row in rows:
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError("Invalid split")
        if row["gloss"] != m["labels"][row["label"]]:
            raise ValueError("Label/gloss mismatch")
    return m
