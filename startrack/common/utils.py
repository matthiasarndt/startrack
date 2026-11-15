import os
from pathlib import Path

import numpy as np
from numpy import unsignedinteger
from numpy._typing import _16Bit, _32Bit, _64Bit, _8Bit


def delete_previous_output(directory, output_list):

    for output_image in output_list:
        if output_image in os.listdir(directory):
            os.remove(os.path.join(directory, output_image))


def list_data_in_directory(directory):

    image_files = []
    all_files = os.listdir(directory)

    for file in all_files:
        if os.path.isfile(Path(directory, file)):
            image_files.append(file)

    return image_files


def get_dtype_from_bit_depth(bit_depth: int) -> type[
    unsignedinteger[_8Bit] | unsignedinteger[_16Bit] | unsignedinteger[_32Bit] | unsignedinteger[_64Bit]]:

    mapping = {
        8: np.uint8,
        16: np.uint16,
        32: np.uint32,
        64: np.uint64,
    }
    if bit_depth not in mapping:
        raise ValueError(f"Unsupported bit depth: {bit_depth}. Expected 8, 16, 32, or 64.")

    return mapping[bit_depth]
