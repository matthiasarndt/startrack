from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class RegistrationConfig:
    data_directory: Path
    working_directory: Path = Path(r"C:\StarTrack")
    ref_frame_name: str | None = None
    bit_depth: int = 16
    verbosity: int = 0
    max_cores: int = 5
    colours: Literal["rgb","mono","rgb+mono"] = "rgb"
    alignment_stars: int = 5
    alignment_factor: int = 6
    binary_threshold: int = 240 # LightFrame does not currently support tuning threshold - so a default fallback of 240 is set here
    blur_radius: float = 0
    ref_min_pixels: int | None = None
    target_min_pixels: int | None = None