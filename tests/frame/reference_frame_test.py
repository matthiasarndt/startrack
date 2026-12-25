import numpy as np
import pytest

from startrack.frame.reference_frame import ReferenceFrame


def make_frame(tmp_path):
    return ReferenceFrame(
        frame_directory=tmp_path,
        frame_name="light.png",
        n_alignment_stars=3,
    )


def test_reference_alignment_vectors_choose_largest_and_sort_angles(tmp_path):
    frame = make_frame(tmp_path)
    frame.centroid_list = np.array([[1, 1], [5, 5], [2, 8]])
    frame.magnitude_list = np.array([5, 50, 20])

    result = frame.compute_alignment_vectors()

    assert result is frame
    assert frame.geometry["i_ref_star"] == 1
    np.testing.assert_array_equal(
        frame.alignment_vectors["coords"],
        [[2, 8], [5, 5], [1, 1]],
    )
    np.testing.assert_allclose(
        frame.alignment_vectors["angles"], [3 * np.pi / 4, 0, -3 * np.pi / 4]
    )


def test_reference_alignment_rejects_empty_catalogue(tmp_path):
    frame = make_frame(tmp_path)
    frame.magnitude_list = np.array([])

    with pytest.raises(ValueError, match="no stars"):
        frame.compute_alignment_vectors()
