from types import SimpleNamespace

import numpy as np
import pytest

from startrack.frame import frame as frame_module
from startrack.frame import target_frame as target_frame_module
from startrack.frame.reference_frame import ReferenceFrame
from startrack.frame.target_frame import TargetFrame


def make_frame(frame_type, tmp_path):
    return frame_type(
        frame_directory=tmp_path,
        frame_name="light.png",
        n_alignment_stars=3,
    )


def test_target_alignment_vectors_try_anchors_by_magnitude(monkeypatch, tmp_path):
    target = make_frame(TargetFrame, tmp_path)
    target.magnitude_list = np.array([2, 10, 5])
    target.centroid_list = np.array([[0, 0], [1, 1], [2, 2]])
    monkeypatch.setattr(target, "compute_geometry", lambda index: {"index": index})
    ref = SimpleNamespace(geometry={}, centroid_list=np.array([[0, 0]]))
    attempted = []

    def fake_match(**kwargs):
        attempted.append(kwargs["candidate_target_geometry"]["index"])
        if attempted == [1]:
            raise ValueError("not a match")
        return {"coords": np.array([[2, 2]])}

    monkeypatch.setattr(target_frame_module, "assess_if_vectors_match", fake_match)

    result = target.compute_alignment_vectors(ref)

    assert attempted == [1, 2]
    assert result is target
    assert target.alignment_vectors["coords"].tolist() == [[2, 2]]


@pytest.mark.parametrize("error", [IndexError("bad index"), ValueError("no match")])
def test_target_alignment_vectors_raise_if_all_candidates_fail(
    monkeypatch, tmp_path, error
):
    target = make_frame(TargetFrame, tmp_path)
    target.magnitude_list = np.array([4, 2])
    target.centroid_list = np.array([[0, 0], [1, 1]])
    monkeypatch.setattr(target, "compute_geometry", lambda index: {"index": index})
    ref = SimpleNamespace(geometry={}, centroid_list=np.array([[0, 0]]))
    monkeypatch.setattr(
        target_frame_module,
        "assess_if_vectors_match",
        lambda **kwargs: (_ for _ in ()).throw(error),
    )

    with pytest.raises(ValueError, match="Could not match target stars"):
        target.compute_alignment_vectors(ref)
    assert not hasattr(target, "alignment_vectors")


def test_target_alignment_rejects_empty_catalogue(tmp_path):
    target = make_frame(TargetFrame, tmp_path)
    target.magnitude_list = np.array([])

    with pytest.raises(ValueError, match="Could not match target stars"):
        target.compute_alignment_vectors(SimpleNamespace())
    assert not hasattr(target, "alignment_vectors")


def test_target_align_requires_computed_vectors(tmp_path):
    target = make_frame(TargetFrame, tmp_path)

    with pytest.raises(RuntimeError, match="Compute alignment vectors"):
        target.align(np.zeros((1, 2, 2)), {"coords": np.zeros((3, 2))})


def test_target_align_warps_supplied_data_to_reference(tmp_path):
    ref = make_frame(ReferenceFrame, tmp_path)
    ref.centroid_list = np.array([[6., 6.], [12., 7.], [8., 14.], [16., 18.]])
    ref.magnitude_list = np.array([100., 90., 80., 70.])
    ref.compute_alignment_vectors()

    target = make_frame(TargetFrame, tmp_path)
    target.centroid_list = ref.centroid_list + [2, 1]
    target.magnitude_list = ref.magnitude_list.copy()
    target.compute_alignment_vectors(ref)

    target_data = np.zeros((1, 25, 25), dtype=np.uint16)
    target_data[0, 7, 8] = 1000
    result = target.align(target_data, ref.alignment_vectors)

    assert result.shape == target_data.shape
    assert result.dtype == target_data.dtype
    assert result[0, 6, 6] >= 995


def test_chained_subclass_generation_and_alignment(monkeypatch, tmp_path):
    ref_image = np.zeros((25, 25), dtype=np.uint8)
    target_image = np.zeros((25, 25), dtype=np.uint8)
    target_image[7, 8] = 200
    centroids = np.array([[6., 6.], [12., 7.], [8., 14.], [16., 18.]])
    magnitudes = np.array([100., 90., 80., 70.])

    def load_mono(load_path, bit_depth):
        assert bit_depth == 8
        assert load_path.name in {"ref.png", "target.png"}
        return ref_image if load_path.name == "ref.png" else target_image

    def characterise(n_stars, pixels_in_stars, mono_frame, threshold):
        assert n_stars == 4
        assert mono_frame is ref_image or mono_frame is target_image
        offset = [0, 0] if mono_frame is ref_image else [2, 1]
        return centroids + offset, magnitudes.copy()

    monkeypatch.setattr(frame_module, "load_mono_frame", load_mono)
    monkeypatch.setattr(
        frame_module, "get_binary_frame_from_mono", lambda **kwargs: np.zeros((25, 25))
    )
    monkeypatch.setattr(
        frame_module, "detect_stars", lambda **kwargs: (4, np.empty((0, 2)))
    )
    monkeypatch.setattr(frame_module, "characterise_stars", characterise)

    ref = ReferenceFrame(
        frame_directory=tmp_path, frame_name="ref.png", n_alignment_stars=4, min_pixels=1,
        binary_threshold=250
    ).generate().compute_alignment_vectors()
    target = TargetFrame(
        frame_directory=tmp_path, frame_name="target.png", n_alignment_stars=4, min_pixels=1,
        binary_threshold=250
    ).generate().compute_alignment_vectors(ref)
    data = target.load_raw_data(colour="mono", bit_depth=8)
    aligned = target.align(data, ref.alignment_vectors)

    assert type(ref) is ReferenceFrame
    assert type(target) is TargetFrame
    np.testing.assert_array_equal(
        target.alignment_vectors["coords"], ref.alignment_vectors["coords"] + [2, 1]
    )
    assert aligned.shape == (1, 25, 25)
    assert aligned.dtype == np.uint8
    assert aligned[0, 6, 6] >= 198


