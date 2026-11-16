from pathlib import Path

import pytest

from startrack.integration.config import IntegrationConfig


def test_integration_config_keeps_defaults_and_paths():
    data_directory = Path("images")

    config = IntegrationConfig(data_directory=data_directory, chunk_size_gb=0)

    assert config.data_directory is data_directory
    assert config.chunk_size_gb == 0
    assert config.working_directory == Path(r"C:\StarTrack")
    assert config.bit_depth == 16
    assert config.verbosity == 0
    assert config.max_cores == 5
    assert config.method == "mean"


@pytest.mark.parametrize(
    "values",
    [
        {"chunk_size_gb": -0.1},
        {"bit_depth": 0},
        {"verbosity": -1},
        {"max_cores": 0},
    ],
)
def test_integration_config_rejects_values_below_minimum(values, tmp_path):
    kwargs = {"data_directory": tmp_path, "chunk_size_gb": 1}
    kwargs.update(values)

    with pytest.raises(ValueError):
        IntegrationConfig(**kwargs)


def test_integration_config_is_frozen(tmp_path):
    config = IntegrationConfig(data_directory=tmp_path, chunk_size_gb=1)

    with pytest.raises(AttributeError):
        config.chunk_size_gb = 2
