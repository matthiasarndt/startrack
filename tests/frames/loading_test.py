from pathlib import Path

import cv2
import numpy as np
import pytest

from startrack.frames import loading


@pytest.mark.parametrize("suffix", [".jpg", ".jpeg", ".png"])
@pytest.mark.parametrize("bit_depth,expected_flag", [(8, cv2.IMREAD_COLOR), (16, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)])
def test_load_rgb_frame_reads_supported_raster_formats_as_rgb(
    monkeypatch, tmp_path, suffix, bit_depth, expected_flag
):
    image_path = tmp_path / f"image{suffix}"
    image_path.touch()
    bgr_frame = np.array([[[1, 2, 3]]], dtype=np.uint8)
    rgb_frame = np.array([[[3, 2, 1]]], dtype=np.uint8)
    calls = {}

    monkeypatch.setattr(
        loading.cv2,
        "imread",
        lambda path, flag: calls.update(path=path, flag=flag) or bgr_frame,
    )
    monkeypatch.setattr(
        loading.cv2,
        "cvtColor",
        lambda frame, code: calls.update(color_code=code) or rgb_frame,
    )

    result = loading.load_rgb_frame(image_path, bit_depth)

    assert result is rgb_frame
    assert calls == {
        "path": str(image_path),
        "flag": expected_flag,
        "color_code": cv2.COLOR_BGR2RGB,
    }


def test_load_rgb_frame_uses_rawpy_for_nef(monkeypatch, tmp_path):
    image_path = tmp_path / "image.NEF"
    image_path.touch()
    expected_rgb = np.zeros((2, 3, 3), dtype=np.uint16)
    calls = {}

    class FakeRaw:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            calls["closed"] = True

        def postprocess(self, **kwargs):
            calls["postprocess"] = kwargs
            return expected_rgb

    monkeypatch.setattr(
        loading.rawpy, "imread", lambda path: calls.update(path=path) or FakeRaw()
    )

    result = loading.load_rgb_frame(image_path, 16)

    assert result is expected_rgb
    assert calls["path"] == str(image_path)
    assert calls["postprocess"] == {"use_camera_wb": True, "output_bps": 16}
    assert calls["closed"] is True


@pytest.mark.parametrize("bit_depth", [8, 16])
def test_load_rgb_frame_raises_if_raster_decoder_returns_none(
    monkeypatch, tmp_path, bit_depth
):
    image_path = tmp_path / "image.png"
    image_path.touch()
    monkeypatch.setattr(loading.cv2, "imread", lambda *args: None)

    with pytest.raises(FileNotFoundError, match="Failed to load image"):
        loading.load_rgb_frame(image_path, bit_depth)


def test_load_rgb_frame_raises_if_raw_decoder_returns_none(monkeypatch, tmp_path):
    image_path = tmp_path / "image.nef"
    image_path.touch()

    class FakeRaw:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def postprocess(self, **kwargs):
            return None

    monkeypatch.setattr(loading.rawpy, "imread", lambda path: FakeRaw())

    with pytest.raises(FileNotFoundError, match="Failed to load image"):
        loading.load_rgb_frame(image_path, 8)


def test_load_rgb_frame_rejects_missing_path_before_decoding(tmp_path):
    with pytest.raises(FileNotFoundError, match="Image file not found"):
        loading.load_rgb_frame(tmp_path / "missing.png", 8)


def test_load_rgb_frame_rejects_unsupported_extension(tmp_path):
    image_path = tmp_path / "image.tiff"
    image_path.touch()

    with pytest.raises(TypeError, match="Unsupported image format"):
        loading.load_rgb_frame(image_path, 8)


@pytest.mark.parametrize("bit_depth", [1, 12, 32])
def test_load_rgb_frame_rejects_unsupported_bit_depth(tmp_path, bit_depth):
    with pytest.raises(ValueError, match="Unsupported bit depth"):
        loading.load_rgb_frame(tmp_path / "image.png", bit_depth)


def test_load_mono_frame_converts_loaded_rgb_to_grayscale(monkeypatch, tmp_path):
    rgb_frame = np.zeros((2, 3, 3), dtype=np.uint8)
    mono_frame = np.ones((2, 3), dtype=np.uint8)
    calls = {}
    monkeypatch.setattr(loading, "load_rgb_frame", lambda path, depth: rgb_frame)
    monkeypatch.setattr(
        loading.cv2,
        "cvtColor",
        lambda frame, code: calls.update(frame=frame, code=code) or mono_frame,
    )

    result = loading.load_mono_frame(tmp_path / "image.png", 8)

    assert result is mono_frame
    assert calls == {"frame": rgb_frame, "code": cv2.COLOR_RGB2GRAY}


@pytest.mark.parametrize("bit_depth", [8, 16])
def test_check_bit_depth_accepts_supported_values(bit_depth):
    assert loading._check_bit_depth(bit_depth) is None


def test_check_bit_depth_accepts_custom_supported_values():
    assert loading._check_bit_depth(12, supported_bit_depth=[12]) is None


def test_check_bit_depth_rejects_unsupported_value():
    with pytest.raises(ValueError, match="Allowed bit depths"):
        loading._check_bit_depth(32)


def test_get_binary_frame_thresholds_without_blur_or_crop():
    mono_frame = np.array([[99, 100, 101, 255]], dtype=np.uint8)

    result = loading.get_binary_frame_from_mono(
        mono_frame, binary_threshold=100, blur_radius=0, crop_factor=1
    )

    np.testing.assert_array_equal(result, [[0, 0, 255, 255]])


def test_get_binary_frame_blurs_using_odd_kernel_size(monkeypatch):
    mono_frame = np.zeros((3, 3), dtype=np.uint8)
    calls = {}
    monkeypatch.setattr(
        loading.cv2,
        "threshold",
        lambda image, threshold, max_value, mode: (threshold, image),
    )
    monkeypatch.setattr(
        loading.cv2,
        "GaussianBlur",
        lambda image, kernel, sigmaX: calls.update(
            kernel=kernel, sigmaX=sigmaX
        ) or image,
    )

    loading.get_binary_frame_from_mono(
        mono_frame, binary_threshold=10, blur_radius=1.1, crop_factor=1
    )

    assert calls == {"kernel": (5, 5), "sigmaX": 1.1}


def test_get_binary_frame_crops_edges_and_preserves_center():
    mono_frame = np.full((10, 10), 255, dtype=np.uint8)

    result = loading.get_binary_frame_from_mono(
        mono_frame, binary_threshold=100, blur_radius=0, crop_factor=0.6
    )

    assert np.all(result[:2] == 0)
    assert np.all(result[-2:] == 0)
    assert np.all(result[:, :2] == 0)
    assert np.all(result[:, -2:] == 0)
    assert np.all(result[2:-2, 2:-2] == 255)


@pytest.mark.parametrize(
    ("threshold", "blur", "crop"),
    [
        (-1, 0, 1),
        (256, 0, 1),
        (0, -0.1, 1),
        (0, 0, 0),
        (0, 0, 1.1),
    ],
)
def test_get_binary_frame_rejects_invalid_parameters(threshold, blur, crop):
    with pytest.raises(ValueError, match="Invalid parameters"):
        loading.get_binary_frame_from_mono(
            np.zeros((2, 2), dtype=np.uint8), threshold, blur, crop
        )


def test_get_binary_frame_rejects_non_8_bit_input():
    with pytest.raises(ValueError, match="Unsupported bit depth"):
        loading.get_binary_frame_from_mono(
            np.zeros((2, 2), dtype=np.uint16), 100, 0, 1
        )


def test_get_binary_frame_accepts_extreme_valid_crop_factor():
    mono_frame = np.full((2, 2), 255, dtype=np.uint8)

    result = loading.get_binary_frame_from_mono(
        mono_frame, binary_threshold=100, blur_radius=0, crop_factor=0.01
    )

    np.testing.assert_array_equal(result, np.full((2, 2), 255, dtype=np.uint8))
