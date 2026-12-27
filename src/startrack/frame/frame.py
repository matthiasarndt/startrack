import math
from typing import Self

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Circle

from startrack.astrometry.geometry import compute_vectors_from_index_star
from startrack.astrometry.stars import characterise_stars, detect_stars
from startrack.frame.loading import load_mono_frame, get_binary_frame_from_mono, load_rgb_frame
from startrack.frame.config import FrameConfig
from startrack.frame.tuner import FrameTuner

class Frame:
    def __init__(self, **kwargs):
        self.config = FrameConfig(**kwargs)
        self.search_radius = self.config.search_radius
        self.binary_threshold: int
        self.min_pixels: int
        self.pixels_in_stars: np.ndarray
        self.n_stars: int
        self.centroid_list: np.ndarray
        self.magnitude_list: np.ndarray
        self.shape: tuple
        self.geometry: dict
        self.alignment_vectors: dict

    def __setattr__(self, key, value):
        # Enforce write-once immutability
        if key in self.__dict__:
            raise AttributeError(f"Attribute '{key}' is frozen and cannot be reassigned.")
        super().__setattr__(key, value)

    @property
    def frame_path(self):
        return self.config.frame_directory / self.config.frame_name

    def generate(self) -> Self:
        mono_frame = load_mono_frame(load_path=self.frame_path, bit_depth=8)

        if self.config.binary_threshold is None or self.config.min_pixels is None:
            tuner = FrameTuner(frame_config=self.config, mono_frame=mono_frame)

        if self.config.binary_threshold is None:
            binary_threshold_mask = tuner.tune_binary_threshold()
            self.binary_threshold = tuner.tuned_binary_threshold
        else:
            self.binary_threshold = self.config.binary_threshold
            binary_threshold_mask = get_binary_frame_from_mono(
                mono_frame=mono_frame,
                binary_threshold=self.binary_threshold,
                blur_radius=self.config.blur_radius,
                crop_factor=self.config.crop_factor
            )

        if self.config.min_pixels is None:
            tuner.tune_min_pixels(binary_threshold_mask=binary_threshold_mask)
            self.min_pixels = tuner.tuned_min_pixels
        else:
            self.min_pixels = self.config.min_pixels

        self.n_stars, self.pixels_in_stars = detect_stars(
            binary_frame=binary_threshold_mask,
            search_radius=self.config.search_radius,
            min_pixels=self.min_pixels,
        )

        self.centroid_list, self.magnitude_list = characterise_stars(
            n_stars=self.n_stars,
            pixels_in_stars=self.pixels_in_stars,
            mono_frame=mono_frame,
            threshold=self.binary_threshold,
        )

        self.shape = mono_frame.shape
        return self

    def compute_geometry(self, i_ref_star):
        return compute_vectors_from_index_star(i_ref_star=i_ref_star, centroid_list=self.centroid_list)

    def _assign_alignment_vectors(self, alignment_vector: dict):
        self.alignment_vectors = alignment_vector

    def load_raw_data(self, colour: str, bit_depth: int) -> np.ndarray:
        match colour:
            case "mono":
                mono_frame = load_mono_frame(
                    load_path=self.frame_path, bit_depth=bit_depth
                )
                return mono_frame[np.newaxis, :, :]
            case "rgb":
                rgb_frame = load_rgb_frame(
                    load_path=self.frame_path, bit_depth=bit_depth
                )
                return np.moveaxis(rgb_frame, -1, 0)
            case "rgb+mono":
                rgb_frame = load_rgb_frame(
                    load_path=self.frame_path, bit_depth=bit_depth
                )
                mono_frame = load_mono_frame(
                    load_path=self.frame_path, bit_depth=bit_depth
                )
                return np.concatenate(
                    (mono_frame[np.newaxis, :, :], np.moveaxis(rgb_frame, -1, 0))
                )
            case _:
                raise ValueError(f"Invalid colour mode: {colour}")

    def show(self, colour: str = "mono", bit_depth: int = 16):
        frame_data = self.load_raw_data(colour=colour, bit_depth=bit_depth)
        if colour == "mono":
            image = frame_data[0]
            cmap = "gray"
        elif colour == "rgb":
            image = np.moveaxis(frame_data, 0, -1)
            cmap = None
        else:
            image = np.moveaxis(frame_data[1:], 0, -1)
            cmap = None

        _, ax = plt.subplots()
        ax.imshow(image, cmap=cmap)

        centroids = getattr(self, "centroid_list", None)
        magnitudes = getattr(self, "magnitude_list", None)
        if centroids is not None and magnitudes is not None:
            for (x, y), magnitude in zip(centroids, magnitudes):
                if np.isfinite(magnitude) and magnitude > 0:
                    radius = math.sqrt(magnitude / math.pi)
                    ax.add_patch(
                        Circle(
                            (x, y),
                            radius=radius,
                            fill=False,
                            edgecolor="red",
                        )
                    )

        ax.set_title(self.config.frame_name)
        ax.set_axis_off()
        plt.show()
