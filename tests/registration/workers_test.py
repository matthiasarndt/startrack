from pathlib import Path
from types import SimpleNamespace

import numpy as np

from startrack.registration import workers
from startrack.registration.workers import (
    _frame_tuning_worker,
    _target_frame_registration_worker,
    targetFrameRegistrationArgs,
)


def make_args(tmp_path):
    ref_frame = SimpleNamespace(alignment_vectors={"coords": np.array([[1, 2]])})
    return targetFrameRegistrationArgs(
        3,
        "target.nef",
        tmp_path,
        12,
        5,
        ref_frame,
        220,
        1,
        "mono",
        16,
    )


def test_frame_tuning_worker_returns_generated_frame():
    frame = SimpleNamespace(generate=lambda: "generated")

    assert _frame_tuning_worker(frame) == "generated"


def test_target_frame_worker_generates_loads_and_aligns(monkeypatch, tmp_path):
    args = make_args(tmp_path)
    target_data = np.zeros((1, 2, 2), dtype=np.uint16)
    vectors = {"coords": np.array([[3, 4]])}
    aligned = np.ones((1, 2, 2), dtype=np.uint16)
    calls = {}

    class FakeFrame:
        def __init__(self, **kwargs):
            calls["init"] = kwargs

        def generate(self):
            calls["generated"] = True

        def load_data(self, **kwargs):
            calls["load"] = kwargs
            return target_data

    monkeypatch.setattr(workers, "LightFrame", FakeFrame)
    monkeypatch.setattr(
        workers,
        "compute_target_alignment_vectors",
        lambda **kwargs: (vectors, {}),
    )
    monkeypatch.setattr(
        workers,
        "align_target_frame_to_reference",
        lambda **kwargs: calls.update(align=kwargs) or aligned,
    )

    result = _target_frame_registration_worker(args)

    assert result == {"i_layer": 3, "frame_data": aligned}
    assert calls["init"] == {
        "frame_directory": tmp_path,
        "frame_name": "target.nef",
        "min_pixels": 12,
        "n_alignment_stars": 5,
        "binary_threshold": 220,
        "blur_radius": 1,
    }
    assert calls["load"] == {"colour": "mono", "bit_depth": 16}
    np.testing.assert_array_equal(calls["align"]["target_align_coords"], vectors["coords"])
    np.testing.assert_array_equal(
        calls["align"]["ref_align_coords"], args.ref_frame.alignment_vectors["coords"]
    )


def test_target_frame_worker_returns_error_details_on_failure(monkeypatch, tmp_path):
    args = make_args(tmp_path)

    class FailingFrame:
        def __init__(self, **kwargs):
            pass

        def generate(self):
            raise RuntimeError("bad target frame")

    monkeypatch.setattr(workers, "LightFrame", FailingFrame)

    result = _target_frame_registration_worker(args)

    assert result["error"] == "bad target frame"
    assert result["i_layer"] == 3
    assert result["image_name"] == "target.nef"
    assert "RuntimeError: bad target frame" in result["traceback"]


def test_target_frame_worker_handles_partial_argument_tuple():
    result = _target_frame_registration_worker(SimpleNamespace(i_layer=9))

    assert result["i_layer"] == 9
    assert result["image_name"] is None
    assert "error" in result
