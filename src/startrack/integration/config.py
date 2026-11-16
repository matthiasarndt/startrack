from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class IntegrationConfig:
    data_directory: Path
    chunk_size_gb: float | int
    working_directory: Path = Path(r"C:\StarTrack")
    bit_depth: int = 16
    verbosity: int = 0
    max_cores: int = 5
    method: Literal["mean", "median", "sigma_gamma_clipping", "weighted_mean"] = "mean"

    def __post_init__(self):
        if self.chunk_size_gb < 0:
            raise ValueError("chunk_size_gb must be >= 0")
        if self.bit_depth <= 0:
            raise ValueError("bit_depth must be > 0")
        if self.verbosity < 0:
            raise ValueError("verbosity must be >= 0")
        if self.max_cores <= 0:
            raise ValueError("max_cores must be > 0")

