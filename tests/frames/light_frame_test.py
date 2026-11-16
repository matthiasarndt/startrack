import numpy as np
import pytest

from startrack.frames import light_frame
from startrack.frames.light_frame import LightFrame


def make_frame(tmp_path, **kwargs):
    settings = {
        "frame_name": "light.png",
        "frame_directory": tmp_path,
        "n_alignment_stars": 2,
    }
    settings.update(kwargs)
    return LightFrame(**settings)


def test_frame_path_combines_configured_directory_and_name(tmp_path):
    frame = make_frame(tmp_path)

    assert frame.frame_path == tmp_path / "light.png"


def test_light_frame_attributes_are_write_once(tmp_path):
    frame = make_frame(tmp_path)

    with pytest.raises(AttributeError, match="config.*frozen"):
        frame.config = frame.config


def test_generate_runs_pipeline_with_configured_min_pixels(monkeypatch, tmp_path):
    mono = np.zeros((4, 5), dtype=np.uint8)
    binary = np.ones((4, 5), dtype=np.uint8)
    pixels = np.array([[1, 2]])
    centroids = np.array([[2.0, 1.0]])
    magnitudes = np.array([50])
    calls = {}
    frame = make_frame(tmp_path, min_pixels=11, binary_threshold=180)

    monkeypatch.setattr(light_frame, "load_mono_frame", lambda **kwargs: mono)
    monkeypatch.setattr(
        light_frame, "get_binary_frame_from_mono", lambda **kwargs: binary
    )
    monkeypatch.setattr(
        light_frame,
        "detect_stars",
        lambda **kwargs: calls.update(detect=kwargs) or (1, pixels),
    )
    monkeypatch.setattr(
        light_frame,
        "characterise_stars",
        lambda **kwargs: calls.update(characterise=kwargs)
        or (centroids, magnitudes),
    )

    result = frame.generate()

    assert result is frame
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


def test_generate_uses_tuner_when_min_pixels_is_not_configured(
    monkeypatch, tmp_path
):
    mono = np.zeros((3, 3), dtype=np.uint8)
    binary = np.zeros((3, 3), dtype=np.uint8)
    tuner_calls = []
    monkeypatch.setattr(light_frame, "load_mono_frame", lambda **kwargs: mono)
    monkeypatch.setattr(
        light_frame, "get_binary_frame_from_mono", lambda **kwargs: binary
    )

    class FakeTuner:
        tuned_min_pixels = 23

        def __init__(self, frame_config, mono_frame):
            tuner_calls.append((frame_config, mono_frame))

        def tune_min_pixels(self):
            tuner_calls.append("tuned")

    monkeypatch.setattr(light_frame, "FrameTuner", FakeTuner)
    monkeypatch.setattr(
        light_frame, "detect_stars", lambda **kwargs: (0, np.empty((0, 2)))
    )
    monkeypatch.setattr(
        light_frame,
        "characterise_stars",
        lambda **kwargs: (np.empty((0, 2)), np.empty(0)),
    )
    frame = make_frame(tmp_path, min_pixels=None)

    frame.generate()

    assert tuner_calls == [(frame.config, mono), "tuned"]
    assert frame.min_pixels == 23


def test_compute_geometry_from_largest_star_uses_highest_magnitude(
    monkeypatch, tmp_path
):
    frame = make_frame(tmp_path)
    frame.magnitude_list = np.array([5, 50, 20])
    expected_geometry = {"i_ref_star": 1}
    calls = []

    monkeypatch.setattr(
        frame,
        "compute_geometry_from_index_star",
        lambda i_ref_star: calls.append(i_ref_star) or expected_geometry,
    )

    result = frame.compute_geometry_from_largest_star()

    assert result is frame
    assert frame.geometry is expected_geometry
    assert calls == [1]


def test_compute_geometry_from_largest_star_rejects_empty_catalogue(tmp_path):
    frame = make_frame(tmp_path)
    frame.magnitude_list = np.array([])

    with pytest.raises(ValueError, match="no stars"):
        frame.compute_geometry_from_largest_star()


def test_compute_geometry_from_index_star_delegates_to_geometry_helper(
    monkeypatch, tmp_path
):
    frame = make_frame(tmp_path)
    centroids = np.array([[1, 2]])
    frame.centroid_list = centroids
    expected = {"ref_star": [1, 2]}
    calls = []
    monkeypatch.setattr(
        light_frame,
        "compute_vectors_from_index_star",
        lambda **kwargs: calls.append(kwargs) or expected,
    )

    result = frame.compute_geometry_from_index_star(0)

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
        light_frame,
        "load_rgb_frame",
        lambda **kwargs: calls.append(("rgb", kwargs)) or rgb,
    )
    monkeypatch.setattr(
        light_frame,
        "load_mono_frame",
        lambda **kwargs: calls.append(("mono", kwargs)) or mono,
    )
    if colour == "rgb+mono":
        monkeypatch.setattr(
            light_frame.cv2,
            "cvtColor",
            lambda image, code: calls.append(("gray", code)) or mono,
        )
    frame = make_frame(tmp_path)

    result = frame.load_data(colour, bit_depth=16)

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
        light_frame,
        "load_mono_frame",
        lambda **kwargs: calls.append(kwargs) or mono,
    )

    frame.load_data("mono", bit_depth=16)

    assert calls == [{"load_path": tmp_path / "light.png", "bit_depth": 16}]


def test_load_data_rejects_unknown_colour_mode(tmp_path):
    with pytest.raises(ValueError, match="Invalid colour mode"):
        make_frame(tmp_path).load_data("infrared", bit_depth=8)


def test_assign_geometry_and_alignment_vectors_store_values(tmp_path):
    frame = make_frame(tmp_path)
    geometry = {"ref_star": [1, 2]}
    vectors = {"coords": np.array([[1, 2]])}

    frame.assign_geometry(geometry)
    frame.assign_alignment_vectors(vectors)

    assert frame.geometry is geometry
    assert frame.alignment_vectors is vectors
