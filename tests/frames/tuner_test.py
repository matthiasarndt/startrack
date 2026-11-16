import numpy as np
import pytest

from startrack.frames import tuner
from startrack.frames.config import FrameConfig
from startrack.frames.tuner import FrameTuner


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


def test_evaluate_min_pixels_returns_target_minus_detected_count(
    monkeypatch, tmp_path
):
    config = make_config(
        tmp_path, n_alignment_stars=5, search_radius=7, verbosity=0
    )
    tuner_instance = FrameTuner(config, np.zeros((3, 3), dtype=np.uint8))
    binary_frame = np.ones((3, 3), dtype=np.uint8)
    calls = []
    monkeypatch.setattr(
        tuner,
        "detect_stars",
        lambda **kwargs: calls.append(kwargs) or (2, np.empty((0, 2))),
    )

    residual = tuner_instance._evaluate_min_pixels(4.6, binary_frame)

    assert residual == 3
    assert calls == [
        {
            "binary_frame": binary_frame,
            "search_radius": 7,
            "min_pixels": 5,
        }
    ]


def test_evaluate_min_pixels_prints_residual_when_verbose(
    monkeypatch, tmp_path, capsys
):
    config = make_config(tmp_path, n_alignment_stars=3, verbosity=1)
    tuner_instance = FrameTuner(config, np.zeros((2, 2), dtype=np.uint8))
    monkeypatch.setattr(
        tuner, "detect_stars", lambda **kwargs: (2, np.empty((0, 2)))
    )

    tuner_instance._evaluate_min_pixels(12.4, np.zeros((2, 2)))

    output = capsys.readouterr().out
    assert "Residual = 1" in output
    assert "star_detect_pixels = 12" in output


def test_tune_min_pixels_builds_binary_frame_and_rounds_bisection_result(
    monkeypatch, tmp_path
):
    mono_frame = np.zeros((4, 4), dtype=np.uint8)
    binary_frame = np.ones((4, 4), dtype=np.uint8)
    config = make_config(tmp_path, binary_threshold=180, blur_radius=2, crop_factor=0.8)
    tuner_instance = FrameTuner(config, mono_frame)
    calls = {}

    monkeypatch.setattr(
        tuner,
        "get_binary_frame_from_mono",
        lambda *args, **kwargs: calls.update(
            image=args[0], parameters=kwargs
        ) or binary_frame,
    )

    def fake_bisect(function, a, b, xtol, args):
        calls["bisect"] = (a, b, xtol, args)
        return 12.6

    monkeypatch.setattr(tuner, "scipy_bisect", fake_bisect)

    result = tuner_instance.tune_min_pixels(min_val=2, max_val=30, xtol=0.5)

    assert result is tuner_instance
    assert tuner_instance.tuned_min_pixels == 13
    assert calls["image"] is mono_frame
    assert calls["parameters"] == {
        "binary_threshold": 180,
        "blur_radius": 2,
        "crop_factor": 0.8,
    }
    assert calls["bisect"] == (2, 30, 0.5, (binary_frame,))


def test_tune_min_pixels_propagates_bisection_errors(monkeypatch, tmp_path):
    tuner_instance = FrameTuner(
        make_config(tmp_path), np.zeros((2, 2), dtype=np.uint8)
    )
    monkeypatch.setattr(
        tuner, "get_binary_frame_from_mono", lambda *args, **kwargs: np.zeros((2, 2))
    )

    def fail_bisect(*args, **kwargs):
        raise ValueError("root is not bracketed")

    monkeypatch.setattr(tuner, "scipy_bisect", fail_bisect)

    with pytest.raises(ValueError, match="root is not bracketed"):
        tuner_instance.tune_min_pixels()
