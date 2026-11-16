import numpy as np
import pytest

from startrack.astrometry.geometry import compute_vectors_from_index_star


def test_compute_vectors_from_index_star_returns_vectors_from_reference():
    centroids = np.array([[1.0, 2.0], [4.0, 6.0], [-2.0, 2.0]])

    result = compute_vectors_from_index_star(1, centroids)

    assert result["i_ref_star"] == 1
    np.testing.assert_array_equal(result["ref_star"], [4.0, 6.0])
    np.testing.assert_array_equal(
        result["non_ref_stars"], [[1.0, 2.0], [-2.0, 2.0]]
    )
    np.testing.assert_allclose(result["ref_magnitudes"], [5.0, np.sqrt(52)])
    np.testing.assert_allclose(
        result["ref_angles"], [np.arctan2(-4, -3), np.arctan2(-4, -6)]
    )


def test_compute_vectors_from_index_star_handles_single_centroid():
    centroids = np.array([[3.0, 5.0]])

    result = compute_vectors_from_index_star(0, centroids)

    assert result["i_ref_star"] == 0
    np.testing.assert_array_equal(result["ref_star"], [3.0, 5.0])
    assert result["non_ref_stars"].shape == (0, 2)
    assert result["ref_magnitudes"].shape == (0,)
    assert result["ref_angles"].shape == (0,)


def test_compute_vectors_from_index_star_accepts_negative_index():
    centroids = np.array([[1.0, 2.0], [4.0, 6.0]])

    result = compute_vectors_from_index_star(-1, centroids)

    assert result["i_ref_star"] == -1
    np.testing.assert_array_equal(result["ref_star"], [4.0, 6.0])
    np.testing.assert_array_equal(result["non_ref_stars"], [[1.0, 2.0]])


def test_compute_vectors_from_index_star_raises_for_empty_centroids():
    with pytest.raises(IndexError):
        compute_vectors_from_index_star(0, np.empty((0, 2)))


@pytest.mark.parametrize("index", [-2, 1])
def test_compute_vectors_from_index_star_raises_for_out_of_range_index(index):
    with pytest.raises(IndexError):
        compute_vectors_from_index_star(index, np.array([[0, 0]]))
