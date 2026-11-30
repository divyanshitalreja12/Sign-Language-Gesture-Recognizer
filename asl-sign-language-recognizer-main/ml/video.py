"""Bounded video decoding shared by data auditing, training and prediction."""

import hashlib
import math

import cv2
import numpy as np

PREPROCESS = {
    "version": 2,
    "size": 224,
    "resize": "aspect_letterbox",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "flip": False,
    "reverse": False,
    "augmentation_version": 2,
}


def boundaries(record, kind, fps, count):
    if kind not in {"original", "pretrimmed"}:
        raise ValueError("Video kind must be original or pretrimmed")
    if kind == "pretrimmed":
        return 0, count
    annotation_fps = float(record.get("annotation_fps", 25))
    if annotation_fps <= 0:
        raise ValueError("Invalid annotation FPS")
    start = max(0, math.ceil((record["frame_start"] - 1) / annotation_fps * fps - 1e-8))
    end = (
        count
        if record["frame_end"] == -1
        else min(count, math.ceil(record["frame_end"] / annotation_fps * fps - 1e-8))
    )
    if start >= end:
        raise ValueError("Annotated sign interval is outside the video")
    return start, end


def info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open video")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not math.isfinite(fps) or fps <= 0 or count <= 0:
        cap.release()
        raise ValueError("Invalid video FPS/frame count")
    # Valid MP4 headers can overstate frame count by one or two frames. Verify
    # the final frame; larger discrepancies still fail the integrity check.
    verified = False
    for correction in range(min(3, count)):
        candidate = count - correction
        cap.set(cv2.CAP_PROP_POS_FRAMES, candidate - 1)
        ok, frame = cap.read()
        if ok:
            count = candidate
            verified = True
            break
    if not verified:
        cap.release()
        raise ValueError("Video is truncated or its reported frame count is inconsistent")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return cap, fps, count


def inspect_video(path, record, kind):
    cap, fps, verified_count = info(path)
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        start, end = boundaries(record, kind, fps, verified_count)
        if (end - start) / fps > 30:
            raise ValueError("Isolated sign exceeds the 30-second audit limit")
        targets = set(np.linspace(start, end - 1, 5).astype(int).tolist())
        hashes = []
        decoded = 0
        width = height = 0
        # Decode sequentially: a header alone is not evidence of a usable video.
        for i in range(end):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Decode failure at frame {i} before required end {end}")
            if i >= start:
                decoded += 1
                height, width = frame.shape[:2]
            if i in targets:
                gray = cv2.cvtColor(cv2.resize(frame, (9, 8)), cv2.COLOR_BGR2GRAY)
                hashes.append(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes())
        return {
            "fps": fps,
            "declared_frames": declared,
            "decoded_sign_frames": decoded,
            "frame_count_adjustment": declared - verified_count,
            "width": width,
            "height": height,
            "duration_s": decoded / fps,
            "start_index": start,
            "end_index_exclusive": end,
            "content_hash": hashlib.sha256(b"".join(hashes)).hexdigest(),
        }
    finally:
        cap.release()


def sample_indices(start, end, frames, rng=None):
    if frames < 1 or end <= start:
        raise ValueError("Invalid sampling interval")
    if rng is None or end - start < frames:
        return np.linspace(start, end - 1, frames).round().astype(int)
    edges = np.linspace(start, end, frames + 1)
    return np.array(
        [
            rng.integers(int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1])))
            for i in range(frames)
        ]
    )


def letterbox(frame, size=224, scale=1.0, offset=(0.0, 0.0)):
    h, w = frame.shape[:2]
    ratio = min(size / h, size / w) * scale
    nh, nw = max(1, round(h * ratio)), max(1, round(w * ratio))
    resized = cv2.resize(
        frame, (nw, nh), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
    )
    output = np.empty((size, size, 3), dtype=np.float32)
    output[:] = np.array(PREPROCESS["mean"]) * 255
    y = int((size - nh) * (0.5 + offset[1]))
    x = int((size - nw) * (0.5 + offset[0]))
    output[y : y + nh, x : x + nw] = resized
    return output


def read_clip(path, frames=16, record=None, kind="pretrimmed", seed=None):
    cap, fps, count = info(path)
    record = record or {}
    rng = np.random.default_rng(seed) if seed is not None else None
    try:
        start, end = boundaries(record, kind, fps, count)
        if (end - start) / fps > 30:
            raise ValueError("Clip exceeds 30 seconds")
        indices = sample_indices(start, end, frames, rng)
        needed = set(indices.tolist())
        sampled = {}

        # --- Spatial augmentation parameters (only applied when rng is set) ---
        scale = float(rng.uniform(0.85, 1.0)) if rng is not None else 1.0
        offset = rng.uniform(-0.20, 0.20, 2) if rng is not None else (0.0, 0.0)
        # Brightness jitter: ±30 pixel intensity shift
        brightness = float(rng.uniform(-30, 30)) if rng is not None else 0.0
        # Contrast jitter: scale pixel deviations from mean
        contrast = float(rng.uniform(0.75, 1.25)) if rng is not None else 1.0
        # Saturation jitter via HSV conversion
        saturation = float(rng.uniform(0.75, 1.25)) if rng is not None else 1.0
        # Horizontal flip with 50% probability
        do_flip = bool(rng.integers(0, 2)) if rng is not None else False

        for i in range(int(indices[-1]) + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode sampled interval at frame {i}")
            if i in needed:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if rng is not None:
                    # Saturation jitter via HSV
                    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
                    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
                    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
                # Brightness + contrast
                rgb = np.clip(
                    (rgb.astype(np.float32) - 127.5) * contrast + 127.5 + brightness,
                    0,
                    255,
                )
                # Horizontal flip
                if do_flip:
                    rgb = rgb[:, ::-1, :]
                sampled[i] = letterbox(rgb, scale=scale, offset=offset)

        array = np.stack([sampled[i] for i in indices]) / 255.0
        array = (array - np.array(PREPROCESS["mean"], np.float32)) / np.array(
            PREPROCESS["std"], np.float32
        )
        return np.ascontiguousarray(array.transpose(0, 3, 1, 2), dtype=np.float32)
    finally:
        cap.release()
