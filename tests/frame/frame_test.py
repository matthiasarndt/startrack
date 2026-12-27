from typing import Self, get_type_hints

import numpy as np
import pytest

from startrack.frame import frame as frame_module
from startrack.frame.frame import Frame
from startrack.frame.reference_frame import ReferenceFrame
from startrack.frame.target_frame import TargetFrame


def make_frame(tmp_path, frame_type=Frame, **kwargs):
    settings = {
        "frame_name": "light.png",
        "frame_directory": tmp_path,
        "n_alignment_stars": 2,
    }
    settings.update(kwargs)
    return frame_type(**settings)


def test_frame_path_combines_configured_directory_and_name(tmp_path):
    frame = make_frame(tmp_path)

    assert frame.frame_path == tmp_path / "light.png"


def test_light_frame_attributes_are_write_once(tmp_path):
    frame = make_frame(tmp_path)

    with pytest.raises(AttributeError, match="config.*frozen"):
        frame.config = frame.config


@pytest.mark.parametrize("frame_type", [Frame, ReferenceFrame, TargetFrame])
def test_generate_return_annotation_preserves_subclass_type(frame_type):
    assert get_type_hints(frame_type.generate)["return"] is Self


@pytest.mark.parametrize("frame_type", [Frame, ReferenceFrame, TargetFrame])
def test_generate_runs_pipeline_with_configured_min_pixels(monkeypatch, tmp_path, frame_type):
    mono = np.zeros((4, 5), dtype=np.uint8)
    binary = np.ones((4, 5), dtype=np.uint8)
    pixels = np.array([[1, 2]])
    centroids = np.array([[2.0, 1.0]])
    magnitudes = np.array([50])
    calls = {}
    frame = make_frame(
        tmp_path, frame_type=frame_type, min_pixels=11, binary_threshold=180
    )

    monkeypatch.setattr(frame_module, "load_mono_frame", lambda **kwargs: mono)
    monkeypatch.setattr(
        frame_module, "get_binary_frame_from_mono", lambda **kwargs: binary
    )
    monkeypatch.setattr(
        frame_module,
        "detect_stars",
        lambda **kwargs: calls.update(detect=kwargs) or (1, pixels),
    )
    monkeypatch.setattr(
        frame_module,
        "characterise_stars",
        lambda **kwargs: calls.update(characterise=kwargs)
        or (centroids, magnitudes),
    )

    result = frame.generate()

    assert result is frame
    assert type(result) is frame_type
    assert frame.min_pixels == 11
    assert frame.n_stars == 1
    assert frame.pixels_in_stars is pixels
    assert frame.centroid_list is centroids
    assert frame.magnitude_list is magnitudes
    assert frame.shape == mono.shape
    assert calls["detect"] == {
        "binary_frame": binary,
        "search_radius": frame.config.search_radius,
        "min_pixels": 11,
    }
    assert calls["characterise"]["threshold"] == 180


@pytest.mark.parametrize("frame_type", [Frame, ReferenceFrame, TargetFrame])
@pytest.mark.parametrize(
    ("binary_threshold", "min_pixels"),
    [(180, 11), (180, None), (None, 11), (None, None), (0, 0)],
)
def test_generate_tunes_only_missing_parameters(
    monkeypatch, tmp_path, frame_type, binary_threshold, min_pixels
):
    mono = np.zeros((3, 3), dtype=np.uint8)
    binary = np.zeros((3, 3), dtype=np.uint8)
    tuner_calls = []
    calls = {}
    monkeypatch.setattr(frame_module, "load_mono_frame", lambda **kwargs: mono)
    monkeypatch.setattr(
        frame_module, "get_binary_frame_from_mono",
        lambda **kwargs: calls.update(binary=kwargs) or binary,
    )

    class FakeTuner:
        tuned_min_pixels = 23
        tuned_binary_threshold = 200

        def __init__(self, frame_config, mono_frame):
            assert frame_config is frame.config
            assert mono_frame is mono
            tuner_calls.append("created")

        def tune_binary_threshold(self):
            tuner_calls.append("threshold")
            return binary

        def tune_min_pixels(self, binary_threshold_mask):
            assert binary_threshold_mask is binary
            tuner_calls.append("min_pixels")

    monkeypatch.setattr(frame_module, "FrameTuner", FakeTuner)
    monkeypatch.setattr(
        frame_module, "detect_stars",
        lambda **kwargs: calls.update(detect=kwargs) or (0, np.empty((0, 2))),
    )
    monkeypatch.setattr(
        frame_module,
        "characterise_stars",
        lambda **kwargs: calls.update(characterise=kwargs)
        or (np.empty((0, 2)), np.empty(0)),
    )
    frame = make_frame(
        tmp_path, frame_type=frame_type, min_pixels=min_pixels,
        binary_threshold=binary_threshold,
    )

    result = frame.generate()

    assert result is frame
    assert type(result) is frame_type
    expected_calls = []
    if binary_threshold is None or min_pixels is None:
        expected_calls.append("created")
    if binary_threshold is None:
        expected_calls.append("threshold")
    if min_pixels is None:
        expected_calls.append("min_pixels")
    assert tuner_calls == expected_calls
    assert frame.binary_threshold == (200 if binary_threshold is None else binary_threshold)
    assert frame.min_pixels == (23 if min_pixels is None else min_pixels)
    assert calls["detect"]["binary_frame"] is binary
    assert calls["detect"]["min_pixels"] == frame.min_pixels
    assert calls["characterise"]["threshold"] == frame.binary_threshold
    if binary_threshold is None:
        assert "binary" not in calls
    else:
        assert calls["binary"]["binary_threshold"] == binary_threshold


def test_compute_geometry_delegates_to_geometry_helper(
    monkeypatch, tmp_path
):
    frame = make_frame(tmp_path)
    centroids = np.array([[1, 2]])
    frame.centroid_list = centroids
    expected = {"ref_star": [1, 2]}
    calls = []
    monkeypatch.setattr(
        frame_module,
        "compute_vectors_from_index_star",
        lambda **kwargs: calls.append(kwargs) or expected,
    )

    result = frame.compute_geometry(0)

    assert result is expected
    assert calls == [{"i_ref_star": 0, "centroid_list": centroids}]


@pytest.mark.parametrize(
    ("colour", "expected_shape"),
    [
        ("mono", (1, 2, 3)),
        ("rgb", (3, 2, 3)),
        ("rgb+mono", (4, 2, 3)),
    ],
)
def test_load_data_returns_channels_first(
    monkeypatch, tmp_path, colour, expected_shape
):
    rgb = np.arange(18, dtype=np.uint8).reshape((2, 3, 3))
    mono = np.arange(6, dtype=np.uint8).reshape((2, 3))
    calls = []
    monkeypatch.setattr(
        frame_module,
        "load_rgb_frame",
        lambda **kwargs: calls.append(("rgb", kwargs)) or rgb,
    )
    monkeypatch.setattr(
        frame_module,
        "load_mono_frame",
        lambda **kwargs: calls.append(("mono", kwargs)) or mono,
    )
    frame = make_frame(tmp_path)

    result = frame.load_raw_data(colour, bit_depth=16)

    assert result.shape == expected_shape
    if colour == "mono":
        np.testing.assert_array_equal(result[0], mono)
        assert calls[0][0] == "mono"
    elif colour == "rgb":
        np.testing.assert_array_equal(result, np.moveaxis(rgb, -1, 0))
        assert calls[0][0] == "rgb"
    else:
        np.testing.assert_array_equal(result[0], mono)
        np.testing.assert_array_equal(result[1:], np.moveaxis(rgb, -1, 0))


def test_load_data_passes_frame_path_and_bit_depth(monkeypatch, tmp_path):
    frame = make_frame(tmp_path)
    calls = []
    mono = np.zeros((2, 2), dtype=np.uint8)
    monkeypatch.setattr(
        frame_module,
        "load_mono_frame",
        lambda **kwargs: calls.append(kwargs) or mono,
    )

    frame.load_raw_data("mono", bit_depth=16)

    assert calls == [{"load_path": tmp_path / "light.png", "bit_depth": 16}]


def test_load_data_can_reload_without_storing_pixels(monkeypatch, tmp_path):
    images = iter([np.zeros((2, 2)), np.ones((2, 2))])
    monkeypatch.setattr(frame_module, "load_mono_frame", lambda **kwargs: next(images))
    frame = make_frame(tmp_path)

    first = frame.load_raw_data("mono", bit_depth=8)
    second = frame.load_raw_data("mono", bit_depth=8)

    np.testing.assert_array_equal(first, np.zeros((1, 2, 2)))
    np.testing.assert_array_equal(second, np.ones((1, 2, 2)))
    assert not hasattr(frame, "_data")


def test_load_data_rejects_unknown_colour_mode(tmp_path):
    with pytest.raises(ValueError, match="Invalid colour mode"):
        make_frame(tmp_path).load_raw_data("infrared", bit_depth=8)
