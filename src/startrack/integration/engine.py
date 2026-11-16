from math import ceil, prod

import numpy as np
from matplotlib import pyplot as plt
from tifffile import imwrite

from startrack.common.utils import delete_previous_output
from startrack.frames.stack import FrameStack
from startrack.integration.config import IntegrationConfig
from startrack.integration.methods import IntegrationMethod

# TODO: Look at bit depth

class IntegrationEngine:
    def __init__(self, **kwargs):
        self.config = IntegrationConfig(**kwargs)
        self.frame_stack: FrameStack

    @property
    def stack_size_gb(self) -> float:
        stack_bytes = (
            prod(self.frame_stack.stack_shape)
            * np.dtype(self.frame_stack.dtype).itemsize
        )
        return stack_bytes / (1024**3)

    @property
    def chunk_width(self) -> int:
        height = self.frame_stack.frame_shape[0]
        bytes_per_row = (
            prod(self.frame_stack.stack_shape)
            * np.dtype(self.frame_stack.dtype).itemsize
            // height
        )
        chunk_size_bytes = self.config.chunk_size_gb * (1024**3)
        return min(height, max(1, int(chunk_size_bytes // bytes_per_row)))

    @property
    def n_chunks(self) -> int:
        return ceil(self.frame_stack.frame_shape[0] / self.chunk_width)

    def integrate_frames(self):

        self._initialise_integration()

        integrator = IntegrationMethod(name=self.config.method)
        stacked_array = self._process_stack(integrator)
        self._save_output_images(stacked_array)

        if self.frame_stack is not None:
            self.frame_stack.close()

        return self

    def _initialise_integration(self):
        self.config.data_directory.mkdir(parents=True, exist_ok=True)
        delete_previous_output(
            directory=self.config.data_directory,
            output_list=[
                "stacked_frame_mono.tiff",
                "processing_stacked_frame_mono.tiff",
                "stacked_frame_rgb.tiff",
                "processing_stacked_frame_rgb.tiff",
            ],
        )
        self.frame_stack = FrameStack.initialise_with_metadata(
            working_directory=self.config.working_directory
        ).open_for_reading()

    def _process_chunk(
        self, chunk_start: int, chunk_end: int, integrator: IntegrationMethod
    ) -> np.ndarray:

        chunk_array = self.frame_stack.memmap[:, :, chunk_start:chunk_end, :].astype(
            np.float32
        )
        chunk_array = chunk_array[~np.all(chunk_array == 0, axis=(1, 2, 3))]
        if chunk_array.shape[0] == 0:
            raise ValueError(
                f"No aligned frames contain data in rows {chunk_start}:{chunk_end}."
            )

        return integrator.apply(chunk_array)

    def _process_stack(self, integrator: IntegrationMethod) -> np.ndarray:

        height, width = self.frame_stack.frame_shape
        stacked_array = np.zeros(
            (self.frame_stack.n_channels, height, width), dtype=np.float32
        )
        fig, image = self._create_preview(stacked_array)

        print(f"Aligned stack requires {self.stack_size_gb:.2f} GiB.")
        print(
            f"Processing in {self.n_chunks} chunks of up to "
            f"{self.config.chunk_size_gb} GiB."
        )

        try:
            for i_chunk in range(self.n_chunks):
                chunk_start = i_chunk * self.chunk_width
                chunk_end = min(chunk_start + self.chunk_width, height)
                stacked_array[:, chunk_start:chunk_end, :] = self._process_chunk(
                    chunk_start, chunk_end, integrator
                )
                self._update_preview(fig, image, stacked_array)
        finally:
            plt.ioff()

        plt.show()
        return stacked_array

    def _create_preview(self, stacked_array: np.ndarray):

        plt.ion()
        fig, ax = plt.subplots()
        fig.set_size_inches(12, 8)
        if self.frame_stack.colours == "mono":
            image = ax.imshow(self._preview_data(stacked_array)[0], cmap="gray", vmin=0, vmax=1)
        elif self.frame_stack.colours == "rgb+mono":
            image = ax.imshow(self._preview_data(stacked_array)[0], cmap="gray", vmin=0, vmax=1)
        else:
            image = ax.imshow(self._preview_data(stacked_array), vmin=0, vmax=1)
        plt.show()

        return fig, image

    def _preview_data(self, stacked_array: np.ndarray) -> np.ndarray:
        max_input_value = (1 << self.frame_stack.bit_depth) - 1
        preview = np.clip(stacked_array / max_input_value, 0, 1)
        if self.frame_stack.colours == "rgb":
            return np.moveaxis(preview, 0, -1)
        return preview

    def _update_preview(
        self, fig, image, stacked_array: np.ndarray
    ) -> None:

        preview = self._preview_data(stacked_array)
        if self.frame_stack.colours == "rgb":
            image.set_data(preview)
        else:
            image.set_data(preview[0])
        fig.canvas.draw()
        fig.canvas.flush_events()

    def _save_output_images(self, stacked_array: np.ndarray) -> None:

        max_input_value = (1 << self.frame_stack.bit_depth) - 1
        scale = np.iinfo(np.uint16).max / max_input_value

        def to_uint16(image: np.ndarray) -> np.ndarray:
            return np.rint(
                np.clip(image.astype(np.float32), 0, max_input_value) * scale
            ).astype(np.uint16)

        if self.frame_stack.colours in ("mono", "rgb+mono"):
            mono_channel = 0
            mono_image = to_uint16(stacked_array[mono_channel])
            mono_path = self.config.data_directory / "stacked_frame_mono.tiff"
            imwrite(mono_path, mono_image)
            imwrite(
                self.config.data_directory / "processing_stacked_frame_mono.tiff",
                mono_image,
            )

        if self.frame_stack.colours == "rgb":
            rgb_channels = stacked_array
        elif self.frame_stack.colours == "rgb+mono":
            rgb_channels = stacked_array[1:4]
        else:
            rgb_channels = None

        if rgb_channels is not None:
            rgb_image = to_uint16(np.moveaxis(rgb_channels, 0, -1))
            imwrite(self.config.data_directory / "stacked_frame_rgb.tiff", rgb_image)
            imwrite(
                self.config.data_directory / "processing_stacked_frame_rgb.tiff",
                rgb_image,
            )

        print("Integration complete.")
