import numpy as np
import pytest

from startrack.frame import tuner
from startrack.frame.config import FrameConfig
from startrack.frame.tuner import FrameTuner


def make_config(tmp_path, **kwargs):
    values = {
        "frame_name": "light.png",
        "frame_directory": tmp_path,
        "n_alignment_stars": 3,
    }
    values.update(kwargs)
    return FrameConfig(**values)


def test_frame_tuner_requires_alignment_star_target(tmp_path):
    config = make_config(tmp_path, n_alignment_stars=None)

    with pytest.raises(ValueError, match="n_alignment_stars must be provided"):
        FrameTuner(config, np.zeros((3, 3), dtype=np.uint8))


def test_evaluate_binary_threshold_counts_pixels_above_threshold(tmp_path):
    mono_frame = np.array([[0, 100], [150, 200]], dtype=np.uint8)
    config = make_config(tmp_path, blur_radius=0, crop_factor=1)
    tuner_instance = FrameTuner(config, mono_frame)

    assert tuner_instance._evaluate_binary_threshold(100, 1) == 1


def test_tune_binary_threshold_returns_mask_and_stores_threshold(monkeypatch, tmp_path):
    mono_frame = np.array([[0, 100], [150, 200]], dtype=np.uint8)
    config = make_config(tmp_path, blur_radius=0, crop_factor=1)
    tuner_instance = FrameTuner(config, mono_frame)

    def fake_bisect(function, a, b, xtol, args):
        assert (a, b, xtol, args) == (1, 255, 1, (2,))
        assert function(100, *args) == 0
        return 100.0

    monkeypatch.setattr(tuner, "scipy_bisect", fake_bisect)

    mask = tuner_instance.tune_binary_threshold(target_proportion=0.5)

    assert tuner_instance.tuned_binary_threshold == 100
    np.testing.assert_array_equal(mask, [[0, 0], [255, 255]])


def test_evaluate_min_pixels_returns_target_minus_detected_count(
    monkeypatch, tmp_path
):
    config = make_config(
        tmp_path, n_alignment_stars=5, search_radius=7, verbosity=0
    )
    tuner_instance = FrameTuner(config, np.zeros((3, 3), dtype=np.uint8))
    pixels = np.array([[0, 0], [1, 0], [2, 0]])
    counts = np.array([6, 7, 10])
    calls = []
    monkeypatch.setattr(
        tuner,
        "count_blobs_with_kmeans",
        lambda **kwargs: calls.append(kwargs["pixels_in_blobs"]) or (2, [], []),
    )

    residual = tuner_instance._evaluate_min_pixels(4.6, pixels, counts)

    assert residual == 3
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], pixels[1:])


def test_evaluate_min_pixels_prints_residual_when_verbose(
    monkeypatch, tmp_path, capsys
):
    config = make_config(tmp_path, n_alignment_stars=3, verbosity=1)
    tuner_instance = FrameTuner(config, np.zeros((2, 2), dtype=np.uint8))
    monkeypatch.setattr(
        tuner, "count_blobs_with_kmeans", lambda **kwargs: (2, [], [])
    )

    tuner_instance._evaluate_min_pixels(12.4, np.empty((0, 2)), np.empty(0))

    output = capsys.readouterr().out
    assert "Residual = 1" in output
    assert "star_detect_pixels = 12" in output


def test_tune_min_pixels_reuses_neighbour_counts_and_rounds_bisection_result(
    monkeypatch, tmp_path
):
    mono_frame = np.zeros((4, 4), dtype=np.uint8)
    binary_frame = np.ones((4, 4), dtype=np.uint8) * 255
    config = make_config(tmp_path, binary_threshold=180, blur_radius=2, crop_factor=0.8)
    tuner_instance = FrameTuner(config, mono_frame)
    calls = {}
    pixels = np.array([[0, 0], [1, 0]])
    counts = np.array([2, 2])

    def fake_count_neighbours(**kwargs):
        calls.setdefault("neighbours", []).append(kwargs)
        return pixels, counts

    def fake_bisect(function, a, b, xtol, args):
        calls["bisect"] = (a, b, xtol, args)
        function(1, *args)
        function(2, *args)
        return 12.6

    monkeypatch.setattr(tuner, "count_blob_neighbours", fake_count_neighbours)
    monkeypatch.setattr(tuner, "count_blobs_with_kmeans", lambda **kwargs: (0, [], []))
    monkeypatch.setattr(tuner, "scipy_bisect", fake_bisect)

    result = tuner_instance.tune_min_pixels(binary_frame, min_val=2, max_val=30, xtol=0.5)

    assert result is tuner_instance
    assert tuner_instance.tuned_min_pixels == 13
    assert len(calls["neighbours"]) == 1
    assert calls["neighbours"][0]["search_array"] is binary_frame
    assert calls["neighbours"][0]["search_distance"] == config.search_radius
    assert calls["bisect"][:3] == (2, 30, 0.5)
    assert calls["bisect"][3][0] is pixels
    assert calls["bisect"][3][1] is counts


def test_tune_min_pixels_propagates_bisection_errors(monkeypatch, tmp_path):
    tuner_instance = FrameTuner(
        make_config(tmp_path), np.zeros((2, 2), dtype=np.uint8)
    )
    def fail_bisect(*args, **kwargs):
        raise ValueError("root is not bracketed")

    monkeypatch.setattr(tuner, "scipy_bisect", fail_bisect)

    with pytest.raises(ValueError, match="root is not bracketed"):
        tuner_instance.tune_min_pixels(np.zeros((2, 2), dtype=np.uint8))
