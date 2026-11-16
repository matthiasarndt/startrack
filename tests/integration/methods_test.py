import numpy as np
import pytest

from startrack.integration.methods import IntegrationMethod


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("mean", [[3.0, 4.0], [5.0, 6.0]]),
        ("MEAN", [[3.0, 4.0], [5.0, 6.0]]),
        ("median", [[3.0, 4.0], [5.0, 6.0]]),
    ],
)
def test_integration_method_aggregates_along_frame_axis(name, expected):
    data = np.array(
        [
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
        ],
        dtype=np.uint16,
    )

    result = IntegrationMethod(name=name).apply(data)

    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.float64


@pytest.mark.parametrize(
    "name",
    ["sigma_gamma_clipping", "weighted_mean", "weighted_mean_average"],
)
def test_unimplemented_integration_methods_currently_return_input(name):
    data = np.arange(12, dtype=np.float32).reshape(3, 2, 2)

    result = IntegrationMethod(name=name).apply(data)

    assert result is data


def test_integration_method_rejects_unknown_name():
    with pytest.raises(ValueError, match="not supported"):
        IntegrationMethod(name="sum").apply(np.ones((2, 2, 2)))


@pytest.mark.parametrize("name", ["mean", "median"])
def test_integration_method_handles_empty_frame_axis(name):
    data = np.empty((0, 2, 2))

    with pytest.warns(RuntimeWarning):
        result = IntegrationMethod(name=name).apply(data)

    assert result.shape == (2, 2)
