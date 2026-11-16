import json

import numpy as np
import pytest

from startrack.frames.stack import FrameStack


@pytest.mark.parametrize(
    ("colour", "channels"),
    [("mono", 1), ("rgb", 3), ("rgb+mono", 4)],
)
def test_frame_stack_reports_channel_and_stack_shape(tmp_path, colour, channels):
    stack = FrameStack.initialise_with_arguments(
        tmp_path, ["frame1", "frame2"], (4, 6), 8, colour
    )

    assert stack.n_channels == channels
    assert stack.stack_shape == (2, channels, 4, 6)


def test_frame_stack_paths_use_prefix_and_extension(tmp_path):
    stack = FrameStack(
        tmp_path, file_prefix="registered", file_type=".bin"
    )

    assert stack.file_path == tmp_path / "registered.bin"
    assert stack.metadata_path == tmp_path / "registered_metadata.json"


def test_frame_stack_rejects_invalid_colour_mode(tmp_path):
    stack = FrameStack.initialise_with_arguments(
        tmp_path, ["frame"], (2, 3), 8, "cmyk"
    )

    with pytest.raises(ValueError, match="Invalid colour mode"):
        _ = stack.n_channels


def test_frame_stack_requires_shape_and_frame_list_for_shape(tmp_path):
    stack = FrameStack(tmp_path)
    stack.frame_shape = None
    stack.frame_list = None

    with pytest.raises(ValueError, match="frame_shape and frame_list"):
        _ = stack.stack_shape


@pytest.mark.parametrize(
    ("bit_depth", "expected_dtype"),
    [(8, np.uint8), (16, np.uint16)],
)
def test_frame_stack_dtype_uses_configured_bit_depth(
    tmp_path, bit_depth, expected_dtype
):
    stack = FrameStack.initialise_with_arguments(
        tmp_path, ["frame"], (2, 3), bit_depth, "mono"
    )

    assert stack.dtype is expected_dtype


def test_frame_stack_create_write_close_and_reopen_round_trip(tmp_path):
    frame_list = ["frame-a", "frame-b"]
    stack = FrameStack.initialise_with_arguments(
        tmp_path, frame_list, (2, 3), 16, "mono"
    )
    stack.create_for_writing()
    first_frame = np.arange(6, dtype=np.uint16).reshape((1, 2, 3))
    second_frame = np.full((1, 2, 3), 9, dtype=np.uint16)

    stack.write_frame(0, first_frame)
    stack.write_frame(1, second_frame)
    stack.close()

    assert stack.memmap is None
    metadata = json.loads(stack.metadata_path.read_text())
    assert metadata == {
        "colours": "mono",
        "bit_depth": 16,
        "frame_shape": [2, 3],
        "frame_list": frame_list,
    }

    reopened = FrameStack.initialise_with_metadata(tmp_path).open_for_reading()
    np.testing.assert_array_equal(reopened.memmap[0], first_frame)
    np.testing.assert_array_equal(reopened.memmap[1], second_frame)
    reopened.close()


def test_frame_stack_write_requires_open_memmap(tmp_path):
    stack = FrameStack.initialise_with_arguments(
        tmp_path, ["frame"], (2, 2), 8, "mono"
    )

    with pytest.raises(RuntimeError, match="Memmap is not open"):
        stack.write_frame(0, np.zeros((1, 2, 2), dtype=np.uint8))


def test_frame_stack_write_rejects_out_of_range_frame_index(tmp_path):
    stack = FrameStack.initialise_with_arguments(
        tmp_path, ["frame"], (2, 2), 8, "mono"
    ).create_for_writing()

    with pytest.raises(IndexError):
        stack.write_frame(1, np.zeros((1, 2, 2), dtype=np.uint8))

    stack.close()


def test_frame_stack_open_for_reading_requires_data_and_metadata(tmp_path):
    stack = FrameStack.initialise_with_arguments(
        tmp_path, ["frame"], (2, 2), 8, "mono"
    )

    with pytest.raises(FileNotFoundError, match="Stack or metadata missing"):
        stack.open_for_reading()


def test_frame_stack_close_without_open_memmap_is_safe(tmp_path):
    stack = FrameStack(tmp_path)

    stack.close()

    assert stack.memmap is None
