from typing import Self

import numpy as np
from scipy.optimize import bisect as scipy_bisect

from startrack.astrometry.stars import detect_stars
from startrack.frames.loading import get_binary_frame_from_mono
from startrack.frames.config import FrameConfig

# TODO: For now, the threshold tuning has been deleted from the code base. A more robust method will be implemented in the future, but at the moment it is too unreliable

class FrameTuner:
    def __init__(self, frame_config: FrameConfig, mono_frame: np.ndarray):
        self.frame_config: FrameConfig = frame_config
        self.mono_array: np.ndarray = mono_frame
        self.tuned_min_pixels: int
        self.tuned_binary_threshold: int
        if frame_config.n_alignment_stars is None:
            raise ValueError(
                "n_alignment_stars must be provided in order to tune a light_frame"
            )

    # TODO: Have a look at how this tuning works

    def tune_min_pixels(self, min_val: float=1.0, max_val: float=1000.0, xtol: float=1) -> Self:

        binary_array = get_binary_frame_from_mono(
            self.mono_array,
            binary_threshold=self.frame_config.binary_threshold,
            blur_radius=self.frame_config.blur_radius,
            crop_factor=self.frame_config.crop_factor,
        )

        raw_result = scipy_bisect(
            self._evaluate_min_pixels,
            a=min_val,
            b=max_val,
            xtol=xtol,
            args=(binary_array,),
        )

        self.tuned_min_pixels = int(round(raw_result))

        return self

    def _evaluate_min_pixels(self, x_evaluate: float, binary_frame: np.ndarray) -> float:

        pixel_threshold = int(round(x_evaluate))

        n_stars, _ = detect_stars(
            binary_frame=binary_frame,
            search_radius=self.frame_config.search_radius,
            min_pixels=pixel_threshold,
        )

        residual = self.frame_config.n_alignment_stars - n_stars

        if self.frame_config.verbosity > 0:
            print(f"Residual = {residual}, from star_detect_pixels = {pixel_threshold}")

        return residual
