import numpy as np
import pytest

from startrack.registration.vector_matching import (
    _match_target_vector_to_ref_vector,
    assess_if_vectors_match,
)


def make_geometry(centroids, anchor_index):
    anchor = centroids[anchor_index]
    others = np.delete(centroids, anchor_index, axis=0)
    delta = others - anchor
    return {
        "non_ref_stars": others,
        "ref_angles": np.arctan2(delta[:, 1], delta[:, 0]),
        "ref_magnitudes": np.linalg.norm(delta, axis=1),
    }


def test_match_target_vector_uses_unique_angle_match():
    ref_centroids = np.array([[0.0, 0.0], [3.0, 4.0]])
    target_centroids = np.array([[10.0, 10.0], [13.0, 14.0], [8.0, 12.0]])
    ref_geometry = make_geometry(ref_centroids, anchor_index=0)
    target_geometry = make_geometry(target_centroids, anchor_index=0)

    coord, angle = _match_target_vector_to_ref_vector(
        ref_geometry, target_geometry, target_centroids, idx_ref_star=0
    )

    np.testing.assert_array_equal(coord, target_centroids[1])
    assert angle == pytest.approx(np.arctan2(4, 3))


def test_match_target_vector_disambiguates_equal_angles_by_radius():
    ref_centroids = np.array([[0.0, 0.0], [3.0, 4.0]])
    target_centroids = np.array(
        [[10.0, 10.0], [13.0, 14.0], [26.0, 30.0], [10.0, 15.0]]
    )
    ref_geometry = make_geometry(ref_centroids, anchor_index=0)
    target_geometry = make_geometry(target_centroids, anchor_index=0)

    coord, _ = _match_target_vector_to_ref_vector(
        ref_geometry, target_geometry, target_centroids, idx_ref_star=0
    )

    np.testing.assert_array_equal(coord, target_centroids[1])


def test_match_target_vector_raises_when_no_angle_or_radius_match():
    ref_geometry = {"ref_angles": np.array([0.0]), "ref_magnitudes": np.array([10.0])}
    target_geometry = {
        "ref_angles": np.array([1.0]),
        "ref_magnitudes": np.array([100.0]),
        "non_ref_stars": np.array([[1.0, 1.0]]),
    }

    with pytest.raises(IndexError):
        _match_target_vector_to_ref_vector(
            ref_geometry, target_geometry, np.array([[0.0, 0.0], [1.0, 1.0]]), 0
        )


def test_match_target_vector_uses_strict_angle_tolerance():
    ref_geometry = {"ref_angles": np.array([0.0]), "ref_magnitudes": np.array([1.0])}
    target_geometry = {
        "ref_angles": np.array([0.01]),
        "ref_magnitudes": np.array([1.0]),
        "non_ref_stars": np.array([[1.0, 1.0]]),
    }

    with pytest.raises(IndexError):
        _match_target_vector_to_ref_vector(
            ref_geometry, target_geometry, np.array([[0.0, 0.0], [1.0, 1.0]]), 0
        )


def test_match_target_vector_uses_custom_angle_and_radius_tolerances():
    ref_geometry = {"ref_angles": np.array([0.0]), "ref_magnitudes": np.array([5.0])}
    target_geometry = {
        "ref_angles": np.array([0.05, -0.05]),
        "ref_magnitudes": np.array([5.1, 5.3]),
        "non_ref_stars": np.array([[2.0, 3.0], [4.0, 5.0]]),
    }

    coord, angle = _match_target_vector_to_ref_vector(
        ref_geometry,
        target_geometry,
        np.array([[0.0, 0.0], [2.0, 3.0], [4.0, 5.0]]),
        idx_ref_star=0,
        angle_tol=0.1,
        radius_scale=2,
    )

    np.testing.assert_array_equal(coord, [2.0, 3.0])
    assert angle == pytest.approx(0.05)


def test_assess_if_vectors_match_matches_stars_and_sorts_angles():
    ref_centroids = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 2.0]])
    target_centroids = ref_centroids + np.array([10.0, 10.0])
    ref_geometry = make_geometry(ref_centroids, anchor_index=0)
    target_geometry = make_geometry(target_centroids, anchor_index=0)

    result = assess_if_vectors_match(
        ref_geometry,
        target_geometry,
        ref_centroids,
        target_centroids,
        idx_candidate_anchor=0,
    )

    assert result["coords"].shape == (3, 2)
    assert result["angles"].shape == (3,)
    assert result["angles"][0] >= result["angles"][1] >= result["angles"][2]
    np.testing.assert_array_equal(
        result["coords"], [[10, 12], [13, 14], [10, 10]]
    )


def test_assess_if_vectors_match_with_only_anchor():
    coords = np.array([[4.0, 5.0]])

    result = assess_if_vectors_match(
        {},
        {},
        coords,
        coords,
        idx_candidate_anchor=0,
    )

    np.testing.assert_array_equal(result["coords"], coords)
    np.testing.assert_array_equal(result["angles"], [0.0])
