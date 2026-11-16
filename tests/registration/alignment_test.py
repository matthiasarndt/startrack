from types import SimpleNamespace

import numpy as np
import pytest

from startrack.registration import alignment


def test_compute_target_alignment_vectors_tries_anchors_by_magnitude(
    monkeypatch,
):
    target = SimpleNamespace(
        magnitude_list=np.array([2, 10, 5]),
        centroid_list=np.array([[0, 0], [1, 1], [2, 2]]),
    )
    target.compute_geometry_from_index_star = lambda index: {"index": index}
    ref = SimpleNamespace(geometry={}, centroid_list=np.array([[0, 0]]))
    attempted = []

    def fake_match(**kwargs):
        attempted.append(kwargs["candidate_target_geometry"]["index"])
        if attempted == [1]:
            raise ValueError("not a match")
        return {"coords": np.array([[2, 2]])}

    monkeypatch.setattr(alignment, "assess_if_vectors_match", fake_match)

    result = alignment.compute_target_alignment_vectors(ref, target)

    assert attempted == [1, 2]
    assert result[0]["coords"].tolist() == [[2, 2]]
    assert result[1] == {"index": 2}


@pytest.mark.parametrize("error", [IndexError("bad index"), ValueError("no match")])
def test_compute_target_alignment_vectors_returns_none_if_all_candidates_fail(
    monkeypatch, error
):
    target = SimpleNamespace(
        magnitude_list=np.array([4, 2]),
        compute_geometry_from_index_star=lambda index: {"index": index},
        centroid_list=np.array([[0, 0], [1, 1]]),
    )
    ref = SimpleNamespace(geometry={}, centroid_list=np.array([[0, 0]]))
    monkeypatch.setattr(
        alignment, "assess_if_vectors_match", lambda **kwargs: (_ for _ in ()).throw(error)
    )

    assert alignment.compute_target_alignment_vectors(ref, target) is None


def test_compute_ref_alignment_vectors_adds_anchor_and_sorts_angles():
    frame = SimpleNamespace(
        geometry={"i_ref_star": 1, "ref_angles": np.array([-1.0, 0.5])},
        centroid_list=np.array([[1, 1], [5, 5], [2, 8]]),
    )

    result = alignment.compute_ref_alignment_vectors(frame)

    np.testing.assert_array_equal(
        result["coords"],
        [[2, 8], [5, 5], [1, 1]],
    )
    np.testing.assert_array_equal(result["angles"], [0.5, 0.0, -1.0])


def test_align_target_frame_warps_each_channel_and_preserves_input_dtype(monkeypatch):
    target = np.arange(12, dtype=np.uint16).reshape((2, 2, 3))
    calls = []
    transform = SimpleNamespace(inverse="inverse-map")
    monkeypatch.setattr(
        alignment, "estimate_transform", lambda *args: calls.append(args) or transform
    )

    def fake_warp(**kwargs):
        calls.append(kwargs)
        return kwargs["image"].astype(np.float64) + 0.9

    monkeypatch.setattr(alignment, "warp", fake_warp)

    result = alignment.align_target_frame_to_reference(
        target, np.array([[0, 0], [1, 0], [0, 1]]), np.array([[0, 0], [1, 0], [0, 1]])
    )

    assert result.dtype == target.dtype
    np.testing.assert_array_equal(result, target)
    assert calls[0][0] == "affine"
    assert calls[0][1].shape == (3, 2)
    assert calls[0][2].shape == (3, 2)
    assert len(calls) == 3
    assert calls[1]["output_shape"] == (2, 3)
    assert calls[1]["preserve_range"] is True


def test_align_target_frame_rejects_empty_channels():
    with pytest.raises(ValueError):
        alignment.align_target_frame_to_reference(
            np.empty((0, 2, 2), dtype=np.uint8),
            np.array([[0, 0], [1, 0], [0, 1]]),
            np.array([[0, 0], [1, 0], [0, 1]]),
        )
