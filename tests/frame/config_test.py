from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from startrack.frame.config import FrameConfig


def test_frame_config_preserves_required_and_default_values(tmp_path):
    config = FrameConfig(
        frame_name="light.nef",
        frame_directory=tmp_path,
        n_alignment_stars=5,
    )

    assert config.frame_name == "light.nef"
    assert config.frame_directory == tmp_path
    assert config.n_alignment_stars == 5
    assert config.min_pixels is None
    assert config.binary_threshold is None
    assert config.verbosity == 0
    assert config.search_radius == 20
    assert config.crop_factor == 0.85
    assert config.blur_radius == 3


def test_frame_config_accepts_explicit_path_and_optional_values(tmp_path):
    config = FrameConfig(
        frame_name="light.nef",
        frame_directory=Path(tmp_path),
        n_alignment_stars=2,
        min_pixels=12,
        binary_threshold=180,
        verbosity=1,
        search_radius=8,
        crop_factor=1,
        blur_radius=0,
    )

    assert config.min_pixels == 12
    assert config.binary_threshold == 180
    assert config.search_radius == 8
    assert config.crop_factor == 1
    assert config.blur_radius == 0


def test_frame_config_is_immutable(tmp_path):
    config = FrameConfig("light.nef", tmp_path, 5)

    with pytest.raises(FrozenInstanceError):
        config.binary_threshold = 100
