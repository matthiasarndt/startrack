import gc
import traceback
from collections import namedtuple

from startrack import LightFrame
from startrack.registration.alignment import (
    align_target_frame_to_reference,
    compute_target_alignment_vectors,
)

# Define named tuples required for parallelisation
targetFrameRegistrationArgs = namedtuple(
    "targetFrameRegistrationArgs",
    [
        "i_layer",
        "image_name",
        "data_dir",
        "min_pixels",
        "n_alignment_stars",
        "ref_frame",
        "binary_threshold",
        "blur_radius",
        "colours",
        "bit_depth",
    ],
)


def _frame_tuning_worker(frame: LightFrame):
    return frame.generate()


def _target_frame_registration_worker(arg_tuple):
    try:
        target_frame = LightFrame(
            frame_directory=arg_tuple.data_dir,
            frame_name=arg_tuple.image_name,
            min_pixels=arg_tuple.min_pixels,
            n_alignment_stars=arg_tuple.n_alignment_stars,
            binary_threshold=arg_tuple.binary_threshold,
            blur_radius=arg_tuple.blur_radius,
        )
        target_frame.generate()
        target_vectors, _ = compute_target_alignment_vectors(
            ref_frame=arg_tuple.ref_frame,
            target_frame=target_frame,
        )
        target_data = target_frame.load_data(
            colour=arg_tuple.colours, bit_depth=arg_tuple.bit_depth
        )
        aligned_data = align_target_frame_to_reference(
            target_data=target_data,
            target_align_coords=target_vectors["coords"],
            ref_align_coords=arg_tuple.ref_frame.alignment_vectors["coords"],
        )
        gc.collect()
        return {
            "i_layer": arg_tuple.i_layer,
            "frame_data": aligned_data,
        }

    except Exception as e:
        return {
            "error": str(e),
            "traceback": traceback.format_exc(),
            "i_layer": getattr(arg_tuple, "i_layer", None),
            "image_name": getattr(arg_tuple, "image_name", None),
        }