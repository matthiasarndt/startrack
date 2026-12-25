from types import SimpleNamespace

import numpy as np
import pytest

from startrack.alignment import warp as alignment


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

    result = alignment.warp_frame_with_coords(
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
        alignment.warp_frame_with_coords(
            np.empty((0, 2, 2), dtype=np.uint8),
            np.array([[0, 0], [1, 0], [0, 1]]),
            np.array([[0, 0], [1, 0], [0, 1]]),
        )
