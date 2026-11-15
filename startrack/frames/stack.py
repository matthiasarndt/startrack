import numpy as np

from startrack.common.metadata import write_metadata_from_obj, read_metadata_into_obj
from startrack.common.utils import get_dtype_from_bit_depth

from functools import cached_property
from pathlib import Path

class FrameStack:
    def __init__(self, working_directory: Path | str, file_prefix: str = "registered_stack", file_type: str = ".dat"):
        self.working_directory = Path(working_directory)
        self.file_prefix: str = file_prefix
        self.file_type: str = file_type
        self.memmap: np.memmap | None = None
        self.frame_list: list
        self.frame_shape: tuple[int, int]
        self.bit_depth: int
        self.colours: str

    @classmethod
    def initialise_with_arguments(cls, working_directory, frame_list, frame_shape, bit_depth, colours, **kwargs):
        instance = cls(working_directory, **kwargs)
        instance.frame_list = frame_list
        instance.frame_shape = frame_shape
        instance.bit_depth = bit_depth
        instance.colours = colours
        return instance

    @classmethod
    def initialise_with_metadata(cls, working_directory: Path | str, **kwargs):
        instance = cls(working_directory=working_directory, **kwargs)

        read_metadata_into_obj(
            obj=instance,
            source_path=instance.metadata_path,
            attributes=["bit_depth", "frame_list", "frame_shape", "colours"]
        )

        if instance.frame_shape is not None:
            instance.frame_shape = tuple(instance.frame_shape)

        return instance

    @cached_property
    def file_path(self) -> Path:
        return self.working_directory / f"{self.file_prefix}{self.file_type}"

    @cached_property
    def metadata_path(self) -> Path:
        return self.working_directory / f"{self.file_path.stem}_metadata.json"

    @property
    def stack_shape(self) -> tuple[int, int, int, int]:
        if self.frame_shape is None or self.frame_list is None:
            raise ValueError("frame_shape and frame_list must be provided to create a new stack.")
        height, width = self.frame_shape
        return len(self.frame_list), self.n_channels, height, width

    @property
    def n_channels(self) -> int:
        match self.colours:
            case "rgb":
                return 3
            case "mono":
                return 1
            case "rgb+mono":
                return 4
            case _:
                raise ValueError(f"Invalid colour mode: {self.colours}")

    @property
    def dtype(self):
        return get_dtype_from_bit_depth(self.bit_depth)

    def create_for_writing(self) -> "FrameStack":
        self.working_directory.mkdir(parents=True, exist_ok=True)

        write_metadata_from_obj(
            obj=self,
            destination_path=self.metadata_path,
            attributes=["colours", "bit_depth", "frame_shape", "frame_list"]
        )

        self.memmap = np.memmap(
            filename=self.file_path,
            dtype=self.dtype,
            mode="w+",
            shape=self.stack_shape,
        )
        return self

    def write_frame(self, index: int, frame_data: np.ndarray):

        if self.memmap is None:
            raise RuntimeError("Memmap is not open. Open the stack for writing/parallel writing first.")

        self.memmap[index] = frame_data
        self.memmap.flush()

    def open_for_reading(self) -> "FrameStack":

        if not self.file_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError(f"Stack or metadata missing in {self.working_directory}.")

        self.memmap = np.memmap(
            filename=self.file_path,
            dtype=self.dtype,
            mode="r",
            shape=self.stack_shape,
        )

        return self

    def close(self):
        if self.memmap is not None:
            self.memmap.flush()
            del self.memmap
            self.memmap = None
