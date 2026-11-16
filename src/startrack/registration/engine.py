from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cached_property

from startrack.common.utils import delete_previous_output, list_data_in_directory
from startrack.frames.light_frame import LightFrame
from startrack.registration.config import RegistrationConfig
from startrack.frames.stack import FrameStack
from startrack.registration.alignment import compute_ref_alignment_vectors
from startrack.registration.workers import (
    _target_frame_registration_worker,
    _frame_tuning_worker,
    targetFrameRegistrationArgs,
)


class RegistrationEngine:
    def __init__(self, **kwargs):
        self.config = RegistrationConfig(**kwargs)
        self.ref_min_pixels: int
        self.target_min_pixels: int
        self.frame_stack: FrameStack
        self.ref_frame: LightFrame

    @cached_property
    def frame_list(self) -> list:
        return list_data_in_directory(self.config.data_directory)

    @cached_property
    def i_ref_frame(self) -> int:
        if self.config.ref_frame_name is None:
            return 0
        return self.frame_list.index(self.config.ref_frame_name)

    @cached_property
    def target_frame_list(self):
        return self.frame_list[: self.i_ref_frame] + self.frame_list[self.i_ref_frame + 1 :]

    def register_frames(self):

        # 1. Initialise registration, create file paths, delete previous outputs
        self._initialise_registration()

        # 2. Register light_ref, calculating tuning parameters for both reference and target cases.
        # The reason that both parameters are calculated from the reference frame, is that the user has the option to
        # select the refrence frame, which means it will definitely be good data. There is a small chance that any of
        # the frames are bad, and therefore the frame will not be able to be registered. This is not a problem down the
        # line, as these frames area skipped. However, during this initilising frame, registration cannot fail as the
        # tuning parameters are required for downstream calculations.
        self._register_reference_frame()

        # 2. Create frame_stack for writing
        self.frame_stack = FrameStack.initialise_with_arguments(
            working_directory=self.config.working_directory,
            frame_list=self.frame_list,
            frame_shape=self.ref_frame.shape,
            bit_depth=self.config.bit_depth,
            colours=self.config.colours,
        ).create_for_writing()

        # 4. Write reference frame into stack
        self.frame_stack.write_frame(
            self.i_ref_frame,
            self.ref_frame.load_data(
                colour=self.config.colours, bit_depth=self.config.bit_depth
            ),
        )

        # 5. Parallel register target frames, and write to frame stack
        self._register_target_frames()

        # 6. Delete frame_stack
        self.frame_stack.close()

    def _initialise_registration(self):

        # 1. Create output directory
        self.config.working_directory.mkdir(parents=True, exist_ok=True)

        # 2. Optionally delete outputs
        delete_previous_output(
            directory=self.config.working_directory,
            output_list=[
                "reference_frame_mono.jpg",
                "reference_frame_rgb.jpg",
                "stacked_frames_mono.jpg",
                "stacked_frames_rgb.jpg",
            ],
        )

        # 3. Ensure len(frames_list) >= 2
        if len(self.frame_list) < 2:
            raise ValueError("Minimum of 2 frames required for registration")

    def _register_reference_frame(self):
        ref_min_pixels = self.config.ref_min_pixels
        target_min_pixels = self.config.target_min_pixels

        if ref_min_pixels is None and target_min_pixels is None:
            ref_tuning_frame = LightFrame(
                frame_directory=self.config.data_directory,
                frame_name=self.frame_list[self.i_ref_frame],
                n_alignment_stars=self.config.alignment_stars,
                verbosity=self.config.verbosity,
                binary_threshold=self.config.binary_threshold,
                blur_radius=self.config.blur_radius,
            )
            target_tuning_frame = LightFrame(
                frame_directory=self.config.data_directory,
                frame_name=self.frame_list[self.i_ref_frame],
                n_alignment_stars=(
                    self.config.alignment_stars * self.config.alignment_factor
                ),
                verbosity=self.config.verbosity,
                binary_threshold=self.config.binary_threshold,
                blur_radius=self.config.blur_radius,
            )

            with ProcessPoolExecutor(max_workers=2) as tuning_executor:
                self.ref_frame, target_tuning_frame = tuning_executor.map(
                    _frame_tuning_worker,
                    (ref_tuning_frame, target_tuning_frame),
                )

            self.ref_min_pixels = self.ref_frame.min_pixels
            self.target_min_pixels = target_tuning_frame.min_pixels
        elif ref_min_pixels is not None and target_min_pixels is not None:
            self.ref_frame = LightFrame(
                frame_directory=self.config.data_directory,
                frame_name=self.frame_list[self.i_ref_frame],
                min_pixels=ref_min_pixels,
                n_alignment_stars=self.config.alignment_stars,
                verbosity=self.config.verbosity,
                binary_threshold=self.config.binary_threshold,
                blur_radius=self.config.blur_radius,
            ).generate()

            self.ref_min_pixels = ref_min_pixels
            self.target_min_pixels = target_min_pixels
        else:
            raise ValueError(
                "ref_min_pixels and target_min_pixels must be provided together"
            )

        self.ref_frame.compute_geometry_from_largest_star()
        self.ref_frame.assign_alignment_vectors(
            compute_ref_alignment_vectors(self.ref_frame)
        )

        return self

    def _register_target_frames(self):
        args_tuple = [
            targetFrameRegistrationArgs(
                i_frame,
                image_name,
                self.config.data_directory,
                self.target_min_pixels,
                self.config.alignment_stars * self.config.alignment_factor,
                self.ref_frame,
                self.config.binary_threshold,
                self.config.blur_radius,
                self.config.colours,
                self.config.bit_depth,
            )
            for i_frame, image_name in enumerate(self.frame_list)
            if i_frame != self.i_ref_frame
        ]

        with ProcessPoolExecutor(max_workers=self.config.max_cores) as executor:
            futures = [
                executor.submit(_target_frame_registration_worker, args)
                for args in args_tuple
            ]

            for future in as_completed(futures):
                result = future.result()
                if "error" in result:
                    print(f"Failed to align {result['image_name']}")
                    continue  # skip this frame

                self.frame_stack.write_frame(
                    result["i_layer"], result["frame_data"]
                )
