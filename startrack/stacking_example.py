from multiprocessing import freeze_support
from pathlib import Path

import psutil

from startrack.common.info import Info
from startrack.common.project_metadata import ProjectMetadata
from startrack.integration.engine import IntegrationEngine
from startrack.registration.engine import RegistrationEngine

# Booleans
REGISTER = 0
INTEGRATE = 1

if __name__ == "__main__":

    # 1. Set up project paths and registration settings
    freeze_support()
    Info.print_logo()
    run_directory = Path(__file__).resolve().parent
    data_directory = run_directory.parent.parent / "data" / "raw_data_horsehead"
    working_directory = Path("C:/") / "StarTrack"
    output_directory = working_directory / "outputs"

    # 2. Calculate max cores
    physical_cores = psutil.cpu_count(logical=False) or 1
    max_cores = max(1, physical_cores - 1)

    # 3. Initialise project metadata for reused values & check if values already exist
    project_metadata = ProjectMetadata(working_directory).load()
    use_saved_tuning = (
        project_metadata.ref_min_pixels is not None
        and project_metadata.target_min_pixels is not None
    )

    # 4. Register the frames to create the frame stack
    if REGISTER:
        registrator = RegistrationEngine(
            data_directory=data_directory,
            working_directory=working_directory,
            ref_frame_name="20210212210734 [ISO400] [60.2s] [f4.7] [288mm].NEF",
            alignment_stars=5,
            alignment_factor=6,
            binary_threshold=240,
            blur_radius=0,
            verbosity=1,
            max_cores=max_cores,
            bit_depth=16,
            colours="rgb",
            ref_min_pixels=project_metadata.ref_min_pixels if use_saved_tuning else None,
            target_min_pixels=project_metadata.target_min_pixels if use_saved_tuning else None,
        )
        registrator.register_frames()

        # 5. Save project metadata if required
        if not use_saved_tuning:
            project_metadata.ref_min_pixels = registrator.ref_min_pixels
            project_metadata.target_min_pixels = registrator.target_min_pixels
            project_metadata.save()

    # 6. Integrate the registered stack
    if INTEGRATE:
        integrator = IntegrationEngine(
            data_directory=output_directory,
            working_directory=working_directory,
            chunk_size_gb=1,
            method="mean",
        )
        integrator.integrate_frames()