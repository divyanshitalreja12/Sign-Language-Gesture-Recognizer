import hashlib
import io
import json
import zipfile
from unittest.mock import patch

import pytest

from ml.data import acquire_archives, audit, build_records, cross_groups, download_one, source_kind
from ml.io import require_space, write_json


def example():
    meta = [
        {
            "gloss": "second",
            "instances": [
                {
                    "video_id": "002",
                    "split": "train",
                    "url": "https://example.org/b.mp4",
                    "frame_start": 1,
                    "frame_end": -1,
                    "signer_id": 0,
                }
            ],
        },
        {
            "gloss": "first",
            "instances": [
                {
                    "video_id": "001",
                    "split": "val",
                    "url": "https://example.org/a.mp4",
                    "frame_start": 1,
                    "frame_end": -1,
                    "signer_id": 1,
                }
            ],
        },
    ]
    splits = {
        "001": {"subset": "val", "action": [1, 1, 20]},
        "002": {"subset": "train", "action": [0, 1, 20]},
    }
    return meta, splits


def test_official_mapping_does_not_follow_filenames_or_metadata_order():
    labels, records = build_records(*example(), expected_classes=2)
    assert labels == ["second", "first"]
    assert records[0]["label"] == 1
    assert records[0]["split"] == "val"


def test_mapping_rejects_conflicts_and_split_changes():
    meta, splits = example()
    splits["001"]["action"][0] = 0
    with pytest.raises(ValueError, match="Conflicting"):
        build_records(meta, splits, expected_classes=2)
    meta, splits = example()
    splits["001"]["subset"] = "test"
    with pytest.raises(ValueError, match="Split mismatch"):
        build_records(meta, splits, expected_classes=2)


def test_original_and_pretrimmed_detection():
    assert source_kind("https://www.youtube.com/watch?v=abc") == "original"
    assert source_kind("https://youtu.be/abc") == "original"
    assert source_kind("https://example.com/youtube.com/foo.mp4") == "pretrimmed"


def test_signer_zero_is_valid_and_cross_split_duplicates_are_reported():
    rows = [
        {"video_id": "a", "split": "train", "signer_id": 0},
        {"video_id": "b", "split": "test", "signer_id": 0},
    ]
    assert cross_groups(rows, "signer_id")[0]["ids"] == ["a", "b"]


def test_audit_accounts_for_missing_corrupt_and_usable(tmp_path, clip):
    root = tmp_path / "dataset"
    records = [
        {
            "video_id": f"00{i}",
            "label": 0,
            "gloss": "book",
            "split": split,
            "url": "https://example.org/clip.mp4",
            "frame_start": 1,
            "frame_end": -1,
            "annotation_fps": 25,
            "signer_id": 0,
        }
        for i, split in enumerate(["train", "val", "test"])
    ]
    write_json(root / "metadata/records.json", records)
    write_json(root / "metadata/label_map.json", ["book"])
    write_json(root / "metadata/provenance.json", {})
    videos = root / "downloads"
    videos.mkdir()
    (videos / "000.avi").write_bytes(clip.read_bytes())
    (videos / "001.mp4").write_bytes(b"broken")
    output = tmp_path / "report"
    result = audit(root, output=output)
    assert result["counts"]["train"]["usable"] == 1
    assert result["counts"]["val"]["corrupt"] == 1
    assert result["counts"]["test"]["missing"] == 1
    first = json.loads((output / "manifest.json").read_text())
    audit(root, output=output)
    assert json.loads((output / "manifest.json").read_text())["fingerprint"] == first["fingerprint"]


def test_disk_floor_prevents_writes(tmp_path):
    with patch("ml.io.shutil.disk_usage") as usage:
        usage.return_value.free = 4 * 1024**3
        with pytest.raises(OSError, match="4 GiB"):
            require_space(tmp_path, incoming=1)


def test_download_resume_skips_existing_file(tmp_path, clip):
    (tmp_path / "123.avi").write_bytes(clip.read_bytes())
    with patch("ml.datasets.acquisition.urlopen") as network:
        result = download_one({"video_id": "123", "url": "https://example.org/v.mp4"}, tmp_path)
    assert result["status"] == "existing"
    network.assert_not_called()


def test_archive_import_validates_mapping_checksum_and_preserves_existing(
    tmp_path, clip, monkeypatch
):
    root = tmp_path / "root"
    row = {"video_id": "001", "label": 0, "gloss": "book", "split": "train"}
    write_json(root / "metadata/records.json", [row])
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("0/001.mp4", clip.read_bytes())
    content = stream.getvalue()
    tree = [
        {
            "path": "WLASL100/shard_001_005.zip",
            "size": len(content),
            "lfs": {"oid": hashlib.sha256(content).hexdigest()},
        }
    ]

    def response(url, **kwargs):
        if url.endswith("folder2label_str.txt"):
            return io.BytesIO(b"0 book\n")
        if "/tree/" in url:
            return io.BytesIO(json.dumps(tree).encode())
        return io.BytesIO(content)

    monkeypatch.setattr("ml.datasets.acquisition.urlopen", response)
    assert acquire_archives(root)["downloaded"] == 1
    path = root / "processed_archive/001.mp4"
    assert path.read_bytes() == clip.read_bytes()
    assert not list(root.glob("*.partial"))
    original_mtime = path.stat().st_mtime_ns
    acquire_archives(root)
    assert path.stat().st_mtime_ns == original_mtime
    tree[0]["lfs"]["oid"] = "incorrect"
    with pytest.raises(ValueError, match="checksum"):
        acquire_archives(root)
    assert not list(root.glob("*.partial"))


def test_duplicate_training_copy_is_explicitly_excluded_without_moving_splits(tmp_path, clip):
    root = tmp_path / "dataset"
    rows = [
        {
            "video_id": str(i),
            "label": 0,
            "gloss": "book",
            "split": split,
            "url": "https://example.org/clip.mp4",
            "frame_start": 1,
            "frame_end": -1,
            "annotation_fps": 25,
            "signer_id": 0,
        }
        for i, split in enumerate(["train", "val"])
    ]
    write_json(root / "metadata/records.json", rows)
    write_json(root / "metadata/label_map.json", ["book"])
    write_json(root / "metadata/provenance.json", {})
    (root / "downloads").mkdir()
    for row in rows:
        (root / "downloads" / (row["video_id"] + ".avi")).write_bytes(clip.read_bytes())
    audit(root, output=tmp_path / "report")
    manifest = json.loads((tmp_path / "report/manifest.json").read_text())
    assert [r["split"] for r in manifest["samples"]] == ["train", "val"]
    assert [r["status"] for r in manifest["samples"]] == ["usable", "usable"]
    assert not manifest["samples"][0]["training_eligible"]
    assert "held-out" in manifest["samples"][0]["training_exclusion_reason"]
    assert json.loads((tmp_path / "report/training_exclusions.json").read_text())[0][
        "matching_heldout_ids"
    ] == ["1"]
