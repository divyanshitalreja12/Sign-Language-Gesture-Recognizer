"""Bounded and resumable acquisition from WLASL sources."""

import json
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from ..io import read_json, require_space, sha256, write_json

EXTENSIONS = (".mp4", ".webm", ".mkv", ".avi", ".mov", ".swf")
MIRROR_REPO = "Voxel51/WLASL"
MIRROR_REVISION = "3cf8daaac08088798f539d62fa511028bf5e6fd0"
MIRROR_BASE = f"https://huggingface.co/datasets/{MIRROR_REPO}/resolve/{MIRROR_REVISION}/"
ARCHIVE_REPO = "aipieces/WLASL100"
ARCHIVE_REVISION = "a708d6b065e79ba6880dbea2618e744a15852bb4"
ARCHIVE_BASE = f"https://huggingface.co/datasets/{ARCHIVE_REPO}/resolve/{ARCHIVE_REVISION}/"


def source_kind(url):
    host = (urlparse(url).hostname or "").lower()
    # Official preprocessing trims YouTube recordings; other URLs are already clips.
    return (
        "original"
        if host in {"youtu.be", "youtube.com", "www.youtube.com", "m.youtube.com"}
        else "pretrimmed"
    )


def locate(directory, vid):
    matches = [
        Path(directory) / (vid + ext)
        for ext in EXTENSIONS
        if (Path(directory) / (vid + ext)).is_file()
    ]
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
                    [
                        sys.executable,
                        "-m",
                        "yt_dlp",
                        "--no-playlist",
                        "--no-progress",
                        "--js-runtimes",
                        "node",
                        "--socket-timeout",
                        str(timeout),
                        "--retries",
                        "0",
                        "--fragment-retries",
                        "0",
                        "--max-filesize",
                        str(limit),
                        "--no-part",
                        "-f",
                        "best[height<=480][ext=mp4]",
                        "-o",
                        str(temp),
                        "--",
                        url,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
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
            from ..video import inspect_video

            inspect_video(temp, record, source_kind(url))
            final = directory / f"{vid}.mp4"
            temp.replace(final)
            return {
                "status": "downloaded",
                "path": str(final.resolve()),
                "kind": source_kind(url),
                "sha256": sha256(final),
            }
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
    pending = [
        r for r in records if retry_failed or log.get(r["video_id"], {}).get("status") != "failed"
    ]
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
    write_json(
        root / "metadata/mirror_provenance.json",
        {
            "repo": MIRROR_REPO,
            "revision": MIRROR_REVISION,
            "metadata_sha256": sha256(metadata),
            "source": MIRROR_BASE + "samples.json",
            "matching_official_ids": sum(r["video_id"] in lookup for r in records),
        },
    )
    stopped = threading.Event()

    def run(row):
        if stopped.is_set():
            return {"status": "paused", "error": "Disk reserve reached"}
        try:
            result = download_one(row, directory, concurrent_workers=workers)
        except OSError as exc:
            stopped.set()
            result = {"status": "paused", "error": str(exc)}
        return {
            **result,
            "source_url": row["url"],
            "mirror_revision": MIRROR_REVISION,
            "kind": "pretrimmed",
        }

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
    from ..video import inspect_video

    root = Path(root)
    directory = root / "processed_archive"
    directory.mkdir(parents=True, exist_ok=True)
    records = {r["video_id"]: r for r in read_json(root / "metadata/records.json")}
    map_url = ARCHIVE_BASE + "folder2label_str.txt"
    with urlopen(map_url, timeout=30) as response:
        mapping_bytes = response.read(1024 * 1024)
    mapping = dict(
        line.split(maxsplit=1) for line in mapping_bytes.decode().splitlines() if line.strip()
    )
    mapping_path = root / "metadata/archive_folder_labels.txt"
    mapping_path.write_bytes(mapping_bytes)
    api_url = f"https://huggingface.co/api/datasets/{ARCHIVE_REPO}/tree/{ARCHIVE_REVISION}/WLASL100"
    with urlopen(api_url, timeout=30) as response:
        tree = json.load(response)
    logpath = root / "archive_log.json"
    log = read_json(logpath) if logpath.exists() else {}
    provenance = {
        "repo": ARCHIVE_REPO,
        "revision": ARCHIVE_REVISION,
        "folder_labels_url": map_url,
        "folder_labels_sha256": sha256(mapping_path),
        "shards": [],
    }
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
            if size != expected_size or (
                item.get("lfs", {}).get("oid") and digest != item["lfs"]["oid"]
            ):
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
                        raise ValueError(
                            f"Archive member conflicts with official vocabulary: {entry.filename}"
                        )
                    if any(
                        locate(root / folder, vid)
                        for folder in ("downloads", "processed_mirror", "processed_archive")
                    ):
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
                        log[vid] = {
                            "status": "downloaded",
                            "archive_url": url,
                            "archive_sha256": digest,
                            "member": entry.filename,
                            "sha256": sha256(final),
                            "kind": "pretrimmed",
                            "revision": ARCHIVE_REVISION,
                            "decoded_sign_frames": details["decoded_sign_frames"],
                        }
                    except (ValueError, OSError) as exc:
                        log[vid] = {"status": "failed", "member": entry.filename, "error": str(exc)}
                        if "4 GiB" in str(exc):
                            raise
                    finally:
                        temp.unlink(missing_ok=True)
                    write_json(logpath, log)
            write_json(root / "metadata/archive_provenance.json", provenance)
            print(
                f"Imported {name}: {sum(v['status'] == 'downloaded' for v in log.values())} recovered clips",
                flush=True,
            )
        finally:
            path.unlink(missing_ok=True)
    return dict(Counter(v["status"] for v in log.values()))
