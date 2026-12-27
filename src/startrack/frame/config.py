from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrameConfig:
    frame_name: str
    frame_directory: Path
    n_alignment_stars: int
    min_pixels: int | None = None
    binary_threshold: int | None = None
    verbosity: int = 0
    search_radius: int = 20
    crop_factor: float | int = 0.85
    blur_radius: float | int = 3


