"""Pinned WLASL metadata, selective acquisition, and auditable manifests."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import zipfile
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .io import fingerprint, read_json, require_space, sha256, write_json

REVISION = "ac00e6be631c1a2a486621b65f202219f3964d6b"
BASE = f"https://raw.githubusercontent.com/dxli94/WLASL/{REVISION}/"
FILES = {
    "WLASL_v0.3.json": "start_kit/WLASL_v0.3.json",
    "nslt_100.json": "code/I3D/preprocess/nslt_100.json",
    "C-UDA-1.0.pdf": "start_kit/C-UDA-1.0.pdf",
}
EXTENSIONS = (".mp4", ".webm", ".mkv", ".avi", ".mov", ".swf")
MIRROR_REPO = "Voxel51/WLASL"
MIRROR_REVISION = "3cf8daaac08088798f539d62fa511028bf5e6fd0"
MIRROR_BASE = f"https://huggingface.co/datasets/{MIRROR_REPO}/resolve/{MIRROR_REVISION}/"
ARCHIVE_REPO = "aipieces/WLASL100"
ARCHIVE_REVISION = "a708d6b065e79ba6880dbea2618e744a15852bb4"
ARCHIVE_BASE = f"https://huggingface.co/datasets/{ARCHIVE_REPO}/resolve/{ARCHIVE_REVISION}/"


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
    labels, records = build_records(read_json(dest / "WLASL_v0.3.json"),
                                    read_json(dest / "nslt_100.json"))
    write_json(dest / "label_map.json", labels)
    write_json(dest / "records.json", records)
    return {"revision": REVISION, "classes": len(labels), "samples": len(records),
            "splits": dict(Counter(r["split"] for r in records))}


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
        records.append({"video_id": vid, "label": label, "gloss": gloss,
                        "split": subset, "signer_id": instance.get("signer_id"),
                        "url": instance["url"], "source": instance.get("source"),
                        "frame_start": instance["frame_start"],
                        "frame_end": instance["frame_end"],
                        "annotation_fps": instance.get("fps", 25),
                        "bbox": instance.get("bbox"),
                        "official_action": entry["action"]})
    if set(label_to_gloss) != set(range(expected_classes)):
        raise ValueError(f"Expected contiguous {expected_classes} official class IDs")
    if len(set(label_to_gloss.values())) != expected_classes:
        raise ValueError("Multiple IDs map to the same gloss")
    return [label_to_gloss[i] for i in range(expected_classes)], records


def source_kind(url):
    host = (urlparse(url).hostname or "").lower()
    # Official preprocessing trims YouTube recordings; other URLs are already clips.
    return "original" if host in {"youtu.be", "youtube.com", "www.youtube.com", "m.youtube.com"} else "pretrimmed"


def locate(directory, vid):
    matches = [Path(directory) / (vid + ext) for ext in EXTENSIONS
               if (Path(directory) / (vid + ext)).is_file()]
    if len(matches) > 1:
        raise ValueError(f"Multiple files for {vid}: {matches}")
    return matches[0] if matches else None


def download_one(record, directory, attempts=2, timeout=15, concurrent_workers=1):
    """Bounded requests, atomic promotion, and resumability at clip granularity."""
    vid, url = record["video_id"], record["url"]
    directory = Path(directory)
    existing = locate(directory, vid)
    if existing:
        return {"status": "existing", "path": str(existing.resolve()), "kind": source_kind(url)}
    limit = 150 * 1024**2
    for attempt in range(attempts):
        require_space(directory, limit * (concurrent_workers + 1))
        temp = directory / f"{vid}.partial"
        try:
            if source_kind(url) == "original":
                result = subprocess.run(
                    [sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-progress", "--js-runtimes", "node",
                     "--socket-timeout", str(timeout), "--retries", "0", "--fragment-retries", "0",
                     "--max-filesize", str(limit), "--no-part", "-f", "best[height<=480][ext=mp4]",
                     "-o", str(temp), "--", url], capture_output=True, text=True, timeout=60)
                if result.returncode or not temp.exists():
                    raise ValueError((result.stderr or "Downloader returned no video")[-1000:])
            else:
                request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urlopen(request, timeout=timeout) as response, temp.open("wb") as output:
                    size = 0
                    start = time.monotonic()
                    while chunk := response.read(256 * 1024):
                        size += len(chunk)
                        if size > limit or time.monotonic() - start > 60:
                            raise ValueError("Video exceeds download size/time limit")
                        require_space(directory, len(chunk))
                        output.write(chunk)
            from .video import inspect_video
            inspect_video(temp, record, source_kind(url))
            final = directory / f"{vid}.mp4"
            temp.replace(final)
            return {"status": "downloaded", "path": str(final.resolve()),
                    "kind": source_kind(url), "sha256": sha256(final)}
        except OSError as exc:
            if "4 GiB" in str(exc):
                temp.unlink(missing_ok=True)
                raise
            error = str(exc)
        except Exception as exc:
            error = str(exc)
        temp.unlink(missing_ok=True)
        time.sleep(0.25)
    return {"status": "failed", "error": error, "url": url}


def acquire(root, limit=None, workers=3, host_failure_limit=5, retry_failed=False):
    root = Path(root)
    records = read_json(root / "metadata/records.json")
    logpath = root / "download_log.json"
    log = read_json(logpath) if logpath.exists() else {}
    directory = root / "downloads"
    directory.mkdir(parents=True, exist_ok=True)
    failures = Counter()
    lock = threading.Lock()
    stopped = threading.Event()
    pending = [r for r in records if retry_failed or log.get(r["video_id"], {}).get("status") != "failed"]
    if limit is not None:
        pending = pending[:limit]

    def run(record):
        if stopped.is_set():
            return {"status": "paused", "error": "Disk reserve reached"}
        host = urlparse(record["url"]).hostname
        with lock:
            if failures[host] >= host_failure_limit:
                return {"status": "deferred", "error": f"Host failure circuit open: {host}"}
        try:
            result = download_one(record, directory, concurrent_workers=workers)
        except OSError as exc:
            stopped.set()
            return {"status": "paused", "error": str(exc)}
        with lock:
            if result["status"] == "failed":
                failures[host] += 1
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, r): r for r in pending}
        for count, future in enumerate(as_completed(futures), 1):
            r = futures[future]
            result = future.result()
            result["updated_at"] = datetime.now(timezone.utc).isoformat()
            log[r["video_id"]] = result
            write_json(logpath, log)
            if count % 25 == 0 or result["status"] in {"downloaded", "paused"}:
                print(f"[{count}/{len(pending)}] {r['video_id']} {result['status']}", flush=True)
    return dict(Counter(v["status"] for v in log.values()))


def cross_groups(rows, key):
    groups = defaultdict(list)
    for r in rows:
        value = r.get(key)
        if value is not None:
            groups[str(value)].append(r)
    return [{"key": k, "ids": [r["video_id"] for r in rs],
             "splits": sorted({r["split"] for r in rs})}
            for k, rs in groups.items() if len(rs) > 1 and len({r["split"] for r in rs}) > 1]


def acquire_mirror(root, workers=3):
    """Recover only missing official IDs from a pinned processed-video mirror."""
    root = Path(root)
    metadata = root / "metadata/mirror_samples.json"
    if not metadata.exists():
        require_space(metadata.parent, 64 * 1024**2)
        with urlopen(MIRROR_BASE + "samples.json", timeout=30) as response:
            content = response.read(64 * 1024**2 + 1)
        if len(content) > 64 * 1024**2:
            raise ValueError("Mirror metadata exceeds size limit")
        json.loads(content)
        metadata.write_bytes(content)
    lookup = {}
    for sample in read_json(metadata)["samples"]:
        path = sample["filepath"]
        vid = Path(path).stem
        if path.startswith("data/") and ".." not in Path(path).parts and path.endswith(".mp4"):
            if vid in lookup:
                raise ValueError(f"Duplicate mirror video ID: {vid}")
            lookup[vid] = sample
    records = read_json(root / "metadata/records.json")
    directory = root / "processed_mirror"
    directory.mkdir(parents=True, exist_ok=True)
    logpath = root / "mirror_log.json"
    log = read_json(logpath) if logpath.exists() else {}
    pending = []
    for row in records:
        vid = row["video_id"]
        if locate(root / "downloads", vid) or vid not in lookup:
            continue
        sample = lookup[vid]
        if sample["gloss"]["label"] != row["gloss"]:
            raise ValueError(f"Mirror label conflicts with official metadata: {vid}")
        pending.append({**row, "url": MIRROR_BASE + sample["filepath"]})
    write_json(root / "metadata/mirror_provenance.json", {
        "repo": MIRROR_REPO, "revision": MIRROR_REVISION,
        "metadata_sha256": sha256(metadata), "source": MIRROR_BASE + "samples.json",
        "matching_official_ids": sum(r["video_id"] in lookup for r in records)})
    stopped = threading.Event()

    def run(row):
        if stopped.is_set():
            return {"status": "paused", "error": "Disk reserve reached"}
        try:
            result = download_one(row, directory, concurrent_workers=workers)
        except OSError as exc:
            stopped.set()
            result = {"status": "paused", "error": str(exc)}
        return {**result, "source_url": row["url"], "mirror_revision": MIRROR_REVISION,
                "kind": "pretrimmed"}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, row): row for row in pending}
        for count, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            log[row["video_id"]] = future.result()
            write_json(logpath, log)
            if count % 25 == 0:
                print(f"Mirror {count}/{len(pending)}", flush=True)
    return dict(Counter(v["status"] for v in log.values()))


def acquire_archives(root):
    """Recover missing official IDs from compact, revision-pinned WLASL-100 shards."""
    from .video import inspect_video
    root = Path(root)
    directory = root / "processed_archive"
    directory.mkdir(parents=True, exist_ok=True)
    records = {r["video_id"]: r for r in read_json(root / "metadata/records.json")}
    map_url = ARCHIVE_BASE + "folder2label_str.txt"
    with urlopen(map_url, timeout=30) as response:
        mapping_bytes = response.read(1024 * 1024)
    mapping = dict(line.split(maxsplit=1) for line in mapping_bytes.decode().splitlines() if line.strip())
    mapping_path = root / "metadata/archive_folder_labels.txt"
    mapping_path.write_bytes(mapping_bytes)
    api_url = f"https://huggingface.co/api/datasets/{ARCHIVE_REPO}/tree/{ARCHIVE_REVISION}/WLASL100"
    with urlopen(api_url, timeout=30) as response:
        tree = json.load(response)
    logpath = root / "archive_log.json"
    log = read_json(logpath) if logpath.exists() else {}
    provenance = {"repo": ARCHIVE_REPO, "revision": ARCHIVE_REVISION,
                  "folder_labels_url": map_url, "folder_labels_sha256": sha256(mapping_path), "shards": []}
    for item in sorted(tree, key=lambda x: x["path"]):
        if not item["path"].endswith(".zip"):
            continue
        name = Path(item["path"]).name
        path = root / (name + ".partial")
        expected_size = item["size"]
        if expected_size > 100 * 1024**2:
            raise ValueError("Unexpectedly large WLASL-100 archive")
        require_space(root, expected_size * 4)
        url = ARCHIVE_BASE + item["path"] + "?download=true"
        try:
            with urlopen(url, timeout=120) as response, path.open("wb") as output:
                size = 0
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > expected_size:
                        raise ValueError("Archive exceeds declared size")
                    require_space(root, len(chunk))
                    output.write(chunk)
            digest = sha256(path)
            if size != expected_size or (item.get("lfs", {}).get("oid") and digest != item["lfs"]["oid"]):
                raise ValueError("Archive size/checksum mismatch")
            provenance["shards"].append({"url": url, "sha256": digest, "bytes": size})
            with zipfile.ZipFile(path) as archive:
                for entry in archive.infolist():
                    if entry.is_dir():
                        continue
                    parts = entry.filename.split("/")
                    if len(parts) != 2 or not parts[1].endswith(".mp4"):
                        raise ValueError("Unexpected archive member layout")
                    vid = Path(parts[1]).stem
                    if vid not in records or mapping.get(parts[0]) != records[vid]["gloss"]:
                        raise ValueError(f"Archive member conflicts with official vocabulary: {entry.filename}")
                    if any(locate(root / folder, vid) for folder in ("downloads", "processed_mirror", "processed_archive")):
                        continue
                    if entry.file_size > 20 * 1024**2:
                        raise ValueError("Archive member exceeds clip limit")
                    require_space(directory, entry.file_size)
                    temp = directory / (vid + ".partial")
                    try:
                        with archive.open(entry) as source, temp.open("wb") as out:
                            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                                out.write(chunk)
                        details = inspect_video(temp, records[vid], "pretrimmed")
                        final = directory / (vid + ".mp4")
                        temp.replace(final)
                        log[vid] = {"status": "downloaded", "archive_url": url, "archive_sha256": digest,
                                    "member": entry.filename, "sha256": sha256(final), "kind": "pretrimmed",
                                    "revision": ARCHIVE_REVISION, "decoded_sign_frames": details["decoded_sign_frames"]}
                    except (ValueError, OSError) as exc:
                        log[vid] = {"status": "failed", "member": entry.filename, "error": str(exc)}
                        if "4 GiB" in str(exc):
                            raise
                    finally:
                        temp.unlink(missing_ok=True)
                    write_json(logpath, log)
            write_json(root / "metadata/archive_provenance.json", provenance)
            print(f"Imported {name}: {sum(v['status'] == 'downloaded' for v in log.values())} recovered clips", flush=True)
        finally:
            path.unlink(missing_ok=True)
    return dict(Counter(v["status"] for v in log.values()))


def audit(root, videos=None, kind="pretrimmed", output="reports/dataset"):
    from .video import inspect_video
    root, output = Path(root), Path(output)
    labels = read_json(root / "metadata/label_map.json")
    records = read_json(root / "metadata/records.json")
    log = read_json(root / "download_log.json") if (root / "download_log.json").exists() else {}
    mirror_log = read_json(root / "mirror_log.json") if (root / "mirror_log.json").exists() else {}
    archive_log = read_json(root / "archive_log.json") if (root / "archive_log.json").exists() else {}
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
            row["training_exclusion_reason"] = "Byte-identical footage exists in an official held-out partition"
            exclusions.append({"video_id": row["video_id"], "reason": row["training_exclusion_reason"],
                               "matching_heldout_ids": heldout_hashes[row["sha256"]]})
    signatures = [{k: r.get(k) for k in ("video_id", "label", "split", "sha256", "kind", "status",
                                        "frame_start", "frame_end", "annotation_fps", "training_eligible")}
                  for r in rows]
    manifest = {"schema_version": 1, "labels": labels, "revision": REVISION,
                "fingerprint": fingerprint(signatures), "samples": rows,
                "provenance": read_json(root / "metadata/provenance.json")}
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
        split_counts[split] = {"expected": len(subset),
                               "available": sum(r["path"] is not None for r in subset),
                               **{s: sum(r["status"] == s for r in subset)
                                  for s in ("usable", "missing", "corrupt")}}
    classes = [{"label": i, "gloss": gloss, "splits": {
        s: {"expected": sum(r["label"] == i and r["split"] == s for r in rows),
            "usable": sum(r["label"] == i and r["split"] == s for r in usable)}
        for s in ("train", "val", "test")}} for i, gloss in enumerate(labels)]
    training_labels = {r["label"] for r in rows if r["training_eligible"]}
    missing_classes = [c["gloss"] for c in classes if c["label"] not in training_labels]
    report = {"fingerprint": manifest["fingerprint"], "classes": classes,
              "counts": split_counts, "missing_training_classes": missing_classes,
              "full_training_ready": not missing_classes,
              "evaluation_complete": all(split_counts[s]["usable"] == split_counts[s]["expected"]
                                         for s in ("val", "test")),
              "exact_duplicates_cross_split": cross_groups(usable, "sha256"),
              "potential_content_duplicates_cross_split": cross_groups(usable, "content_hash"),
              "source_overlap_cross_split": cross_groups(rows, "url"),
              "signer_overlap_cross_split": cross_groups(rows, "signer_id"),
              "missing_signer_metadata": [r["video_id"] for r in rows if r.get("signer_id") is None],
              "training_exclusions": exclusions,
              "training_eligible_count": sum(r["training_eligible"] for r in rows),
              "training_eligible_ids": [r["video_id"] for r in rows if r["training_eligible"]],
              "usable_ids": {s: [r["video_id"] for r in usable if r["split"] == s]
                             for s in ("train", "val", "test")},
              "protocol": "Official WLASL split assignments; exact held-out duplicates excluded from training and disclosed; signer independence is not asserted."}
    write_json(output / "audit.json", report)
    write_json(output / "training_exclusions.json", exclusions)
    lines = ["# WLASL-100 dataset audit", "", report["protocol"], "",
             "| Split | Expected | Usable | Missing | Corrupt |", "|---|---:|---:|---:|---:|"]
    for s, c in split_counts.items():
        lines.append(f"| {s} | {c['expected']} | {c['usable']} | {c['missing']} | {c['corrupt']} |")
    lines += ["", f"Full training ready: **{report['full_training_ready']}**.",
              f"Evaluation coverage complete: **{report['evaluation_complete']}**.",
              f"Missing training classes: {', '.join(missing_classes) or 'none'}.", "",
              f"Eligible training clips: **{report['training_eligible_count']}**; explicit duplicate exclusions: **{len(exclusions)}**.",
              f"Cross-split exact duplicate groups: {len(report['exact_duplicates_cross_split'])}.",
              f"Cross-split content-hash candidates: {len(report['potential_content_duplicates_cross_split'])}.",
              f"Cross-split signer groups: {len(report['signer_overlap_cross_split'])}.", "",
              "Every expected sample and exclusion reason is recorded in manifest.json.",
              "Content hashes are screening candidates, not proof of duplicate signing."]
    (output / "audit.md").write_text("\n".join(lines) + "\n")
    return {"counts": split_counts, "full_training_ready": not missing_classes,
            "manifest": str(output / "manifest.json")}
