from pathlib import Path

from startrack.registration.config import RegistrationConfig


def test_registration_config_keeps_expected_defaults(tmp_path):
    config = RegistrationConfig(data_directory=tmp_path)

    assert config.data_directory is tmp_path
    assert config.working_directory == Path(r"C:\StarTrack")
    assert config.ref_frame_name is None
    assert config.bit_depth == 16
    assert config.verbosity == 0
    assert config.max_cores == 5
    assert config.colours == "rgb"
    assert config.alignment_stars == 5
    assert config.alignment_factor == 6
    assert config.binary_threshold == 240
    assert config.blur_radius == 0
    assert config.ref_min_pixels is None
    assert config.target_min_pixels is None


def test_registration_config_accepts_explicit_tuning_and_modes(tmp_path):
    config = RegistrationConfig(
        data_directory=tmp_path,
        working_directory=tmp_path / "work",
        ref_frame_name="reference.nef",
        colours="mono",
        alignment_stars=1,
        alignment_factor=1,
        ref_min_pixels=2,
        target_min_pixels=3,
    )

    assert config.ref_frame_name == "reference.nef"
    assert config.colours == "mono"
    assert config.ref_min_pixels == 2
    assert config.target_min_pixels == 3


def test_registration_config_is_frozen(tmp_path):
    config = RegistrationConfig(data_directory=tmp_path)

    try:
        config.bit_depth = 8
    except AttributeError:
        pass
    else:
        raise AssertionError("RegistrationConfig should be immutable")
