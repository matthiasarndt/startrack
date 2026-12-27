from typing import Self

import numpy as np
from scipy.optimize import bisect as scipy_bisect

from startrack.astrometry.blobs import count_blob_neighbours, count_blobs_with_kmeans
from startrack.frame.loading import get_binary_frame_from_mono
from startrack.frame.config import FrameConfig

class FrameTuner:
    def __init__(self, frame_config: FrameConfig, mono_frame: np.ndarray):
        self.frame_config: FrameConfig = frame_config
        self.mono_array: np.ndarray = mono_frame
        self.binary_threshold_mask: np.ndarray
        self.tuned_min_pixels: int
        self.tuned_binary_threshold: int
        if frame_config.n_alignment_stars is None:
            raise ValueError(
                "n_alignment_stars must be provided in order to tune a light_frame"
            )

    def tune_binary_threshold(self, min_val: int = 1, max_val: int = 255, xtol: int = 1, target_proportion: float = 0.001) -> Self:

        # Calculate the target pixels count, based on the target_proportion
        height, width = self.mono_array.shape[:2]
        n_frame_pixels = height * width
        n_target_pixels = int(round(n_frame_pixels * target_proportion))

        # Optimisation with biset method for speed
        raw_result = scipy_bisect(
            self._evaluate_binary_threshold,
            a=min_val,
            b=max_val,
            xtol=xtol,
            args=(n_target_pixels,),
        )

        # This binary threshold mask will be used for part 2 of the tuning, self.tune_min_pixels
        binary_threshold_mask = get_binary_frame_from_mono(
            self.mono_array,
            binary_threshold=raw_result,
            blur_radius=self.frame_config.blur_radius,
            crop_factor=self.frame_config.crop_factor,
        )
        self.tuned_binary_threshold = int(round(raw_result))

        return binary_threshold_mask

    def _evaluate_binary_threshold(self, x_evaluate: float, n_target_pixels: int) -> float:

        # Binary threshold is performed so that after the binary thresholding, 0.1% of stars remain, which can then be used for star cataloguing.
        binary_array = get_binary_frame_from_mono(
            self.mono_array,
            binary_threshold=x_evaluate,
            blur_radius=self.frame_config.blur_radius,
            crop_factor=self.frame_config.crop_factor,
        )

        n_pixels = np.count_nonzero(binary_array)
        residual = n_pixels - n_target_pixels

        if self.frame_config.verbosity > 0:
            print(f"Residual = {residual}, from binary_threshold = {x_evaluate}")

        return residual

    def tune_min_pixels(self, binary_threshold_mask: np.ndarray, min_val: float=1.0, max_val: float=1000.0, xtol: float=1) -> Self:

        pixels, neighbour_counts = count_blob_neighbours(
            search_array=binary_threshold_mask,
            search_distance=self.frame_config.search_radius,
        )

        raw_result = scipy_bisect(
            self._evaluate_min_pixels,
            a=min_val,
            b=max_val,
            xtol=xtol,
            args=(pixels, neighbour_counts),
        )

        self.tuned_min_pixels = int(round(raw_result))

        return self

    def _evaluate_min_pixels(self, x_evaluate: float, pixels: np.ndarray, neighbour_counts: np.ndarray) -> float:

        pixel_threshold = int(round(x_evaluate))
        pixels_in_stars = pixels[neighbour_counts > pixel_threshold + 1]

        n_stars, _, _ = count_blobs_with_kmeans(pixels_in_blobs=pixels_in_stars)

        residual = self.frame_config.n_alignment_stars - n_stars

        if self.frame_config.verbosity > 0:
            print(f"Residual = {residual}, from star_detect_pixels = {pixel_threshold}")

        return residual
