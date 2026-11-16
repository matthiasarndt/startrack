import numpy as np
import pytest

from startrack.common.utils import (
    delete_previous_output,
    get_dtype_from_bit_depth,
    list_data_in_directory,
)


def test_delete_previous_output_removes_only_named_existing_outputs(tmp_path):
    existing_output = tmp_path / "stack.tif"
    keep_file = tmp_path / "keep.tif"
    existing_output.write_text("output")
    keep_file.write_text("keep")

    delete_previous_output(
        tmp_path, ["stack.tif", "already_missing.tif"]
    )

    assert not existing_output.exists()
    assert keep_file.exists()


def test_list_data_in_directory_returns_files_but_not_subdirectories(tmp_path):
    (tmp_path / "image_a.tif").write_text("a")
    (tmp_path / "image_b.fits").write_text("b")
    (tmp_path / "subdirectory").mkdir()

    assert set(list_data_in_directory(tmp_path)) == {
        "image_a.tif",
        "image_b.fits",
    }


@pytest.mark.parametrize(
    ("bit_depth", "expected_dtype"),
    [
        (8, np.uint8),
        (16, np.uint16),
        (32, np.uint32),
        (64, np.uint64),
    ],
)
def test_get_dtype_from_bit_depth_returns_unsigned_dtype(bit_depth, expected_dtype):
    assert get_dtype_from_bit_depth(bit_depth) is expected_dtype


@pytest.mark.parametrize("bit_depth", [1, 12, 24, 128, "16"])
def test_get_dtype_from_bit_depth_rejects_unsupported_depth(bit_depth):
    with pytest.raises(ValueError, match="Unsupported bit depth"):
        get_dtype_from_bit_depth(bit_depth)
