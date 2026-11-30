import cv2
import numpy as np
import pytest

from ml.video import PREPROCESS, boundaries, inspect_video, read_clip, sample_indices


def test_fps_scaled_boundaries_and_no_double_trim():
    row = {"frame_start": 26, "frame_end": 50, "annotation_fps": 25}
    assert boundaries(row, "original", 50, 200) == (50, 100)
    assert boundaries(row, "pretrimmed", 50, 200) == (0, 200)
    assert boundaries({**row, "frame_end": -1}, "original", 50, 200) == (50, 200)


def test_short_sampling_repeats_and_preserves_order():
    indices = sample_indices(3, 5, 16)
    assert len(indices) == 16 and set(indices) == {3, 4}
    assert (np.diff(indices) >= 0).all()
    for seed in range(10):
        indices = sample_indices(0, 200, 16, np.random.default_rng(seed))
        assert (np.diff(indices) > 0).all()


def test_rgb_normalization_temporal_order_and_determinism(clip):
    result = read_clip(clip)
    assert result.shape == (16, 3, 224, 224)
    assert result.dtype == np.float32
    assert np.array_equal(result, read_clip(clip))
    pixels = result[:, :, 112, 112] * np.array(PREPROCESS["std"]) + np.array(PREPROCESS["mean"])
    assert pixels[0, 0] > pixels[0, 2]  # Input is BGR, model receives RGB.
    assert pixels[-1, 2] > pixels[0, 2]  # Blue intensity increases with frame index.
    assert np.array_equal(read_clip(clip, seed=1), read_clip(clip, seed=1))
    assert not np.array_equal(read_clip(clip, seed=1), read_clip(clip, seed=2))


def test_inspection_decodes_interval_and_rejects_invalid(clip, tmp_path):
    info = inspect_video(clip, {}, "pretrimmed")
    assert info["decoded_sign_frames"] == 20
    assert info["duration_s"] == pytest.approx(0.8)
    assert (
        inspect_video(clip, {"frame_start": 6, "frame_end": 10}, "original")["decoded_sign_frames"]
        == 5
    )
    with pytest.raises(ValueError):
        read_clip(tmp_path / "missing.mp4")


def test_container_rounding_is_corrected_but_large_truncation_rejected(clip, monkeypatch):
    original = cv2.VideoCapture

    class MiscountedCapture:
        adjustment = 1

        def __init__(self, path):
            self.cap = original(path)

        def get(self, prop):
            result = self.cap.get(prop)
            return result + self.adjustment if prop == cv2.CAP_PROP_FRAME_COUNT else result

        def __getattr__(self, name):
            return getattr(self.cap, name)

    monkeypatch.setattr(cv2, "VideoCapture", MiscountedCapture)
    info = inspect_video(clip, {}, "pretrimmed")
    assert info["decoded_sign_frames"] == 20
    assert info["frame_count_adjustment"] == 1
    assert read_clip(clip).shape == (16, 3, 224, 224)
    MiscountedCapture.adjustment = 20
    with pytest.raises(ValueError, match="truncated"):
        inspect_video(clip, {}, "pretrimmed")
