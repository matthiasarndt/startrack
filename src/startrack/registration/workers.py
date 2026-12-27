import gc
import traceback
from collections import namedtuple

from startrack import Frame
from startrack.frame.target_frame import TargetFrame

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


def _frame_tuning_worker(frame: Frame):
    return frame.generate()


def _target_frame_registration_worker(arg_tuple):
    try:
        target_frame = TargetFrame(
            frame_directory=arg_tuple.data_dir,
            frame_name=arg_tuple.image_name,
            min_pixels=arg_tuple.min_pixels,
            n_alignment_stars=arg_tuple.n_alignment_stars,
            binary_threshold=arg_tuple.binary_threshold,
            blur_radius=arg_tuple.blur_radius,
        )
        target_frame.generate()
        target_frame.compute_alignment_vectors(arg_tuple.ref_frame)
        target_data = target_frame.load_raw_data(
            colour=arg_tuple.colours, bit_depth=arg_tuple.bit_depth
        )
        aligned_data = target_frame.align(
            target_data, arg_tuple.ref_frame.alignment_vectors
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