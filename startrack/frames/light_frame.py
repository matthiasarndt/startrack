import cv2
import numpy as np

from startrack.astrometry.geometry import compute_vectors_from_index_star
from startrack.astrometry.stars import characterise_stars, detect_stars
from startrack.frames.loading import load_mono_frame, get_binary_frame_from_mono, load_rgb_frame
from startrack.frames.config import FrameConfig
from startrack.frames.tuner import FrameTuner

class LightFrame:
    def __init__(self, **kwargs):
        self.config = FrameConfig(**kwargs)
        self.search_radius = self.config.search_radius
        self.binary_threshold = self.config.binary_threshold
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

    def generate(self) -> "LightFrame":

        mono_frame = load_mono_frame(load_path=self.frame_path, bit_depth=8)

        binary_frame = get_binary_frame_from_mono(
            mono_frame=mono_frame,
            binary_threshold=self.config.binary_threshold,
            blur_radius=self.config.blur_radius,
            crop_factor=self.config.crop_factor
        )

        if self.config.min_pixels is None:
            tuner = FrameTuner(frame_config=self.config, mono_frame=mono_frame)
            tuner.tune_min_pixels()
            self.min_pixels = tuner.tuned_min_pixels
        else:
            self.min_pixels = self.config.min_pixels

        self.n_stars, self.pixels_in_stars = detect_stars(
            binary_frame=binary_frame,
            search_radius=self.config.search_radius,
            min_pixels=self.min_pixels,
        )

        self.centroid_list, self.magnitude_list = characterise_stars(
            n_stars=self.n_stars,
            pixels_in_stars=self.pixels_in_stars,
            mono_frame=mono_frame,
            threshold=self.config.binary_threshold,
        )

        self.shape = mono_frame.shape
        return self

    def compute_geometry_from_largest_star(self):
        if self.magnitude_list.size == 0:
            raise ValueError("Cannot compute geometry: no stars were detected in the frame.")

        self.geometry = self.compute_geometry_from_index_star(i_ref_star=np.argmax(self.magnitude_list))
        return self

    def compute_geometry_from_index_star(self, i_ref_star):
        return compute_vectors_from_index_star(i_ref_star=i_ref_star, centroid_list=self.centroid_list)

    def assign_geometry(self, geometry: dict):
        self.geometry = geometry

    def assign_alignment_vectors(self, alignment_vector: dict):
        self.alignment_vectors = alignment_vector

    def load_data(self, colour: str, bit_depth: int) -> np.ndarray:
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
                mono_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
                return np.concatenate(
                    (mono_frame[np.newaxis, :, :], np.moveaxis(rgb_frame, -1, 0))
                )
            case _:
                raise ValueError(f"Invalid colour mode: {colour}")