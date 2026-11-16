import tracemalloc
from pathlib import Path

from matplotlib import pyplot as plt

from startrack.frames.light_frame import LightFrame
from startrack.registration.alignment import (
    align_target_frame_to_reference,
    compute_ref_alignment_vectors,
    compute_target_alignment_vectors,
)


if __name__ == "__main__":

    # 1. Set up project paths and registration settings
    project_directory = Path(__file__).resolve().parent
    data_directory = project_directory.parent.parent / "data" / "raw_data_m45"
    verbosity = 0
    binary_threshold = 254
    blur_radius = 0
    alignment_stars = 5

    # 2. Set up memory tracking
    tracemalloc.start()
    snapshot_before = tracemalloc.take_snapshot()

    # 3. Register reference frame
    ref_frame = LightFrame(
        frame_directory=data_directory,
        frame_name="L_0786_ISO800_90s__NA.NEF",
        n_alignment_stars=alignment_stars,
        min_pixels=750,
        verbosity=verbosity,
        binary_threshold=binary_threshold,
        blur_radius=blur_radius,
    ).generate()

    # 4. Calculate alignment vectors for reference frame
    ref_frame.compute_geometry_from_largest_star()
    ref_frame.assign_alignment_vectors(
        compute_ref_alignment_vectors(ref_frame)
    )

    # 5. Register target frame
    target_frame = LightFrame(
        frame_directory=data_directory,
        frame_name="L_0787_ISO800_90s__NA.NEF",
        n_alignment_stars=alignment_stars * 6,
        min_pixels=235,
        verbosity=verbosity,
        binary_threshold=binary_threshold,
        blur_radius=blur_radius,
    ).generate()

    # 6. Calculate alignment vectors for reference frame
    target_vectors, _ = compute_target_alignment_vectors(
        ref_frame=ref_frame,
        target_frame=target_frame,
    )
    target_frame.assign_alignment_vectors(target_vectors)

    # 7. Load target frame from disk and align
    target_data = target_frame.load_data(colour="mono", bit_depth=8)
    target_frame_aligned = align_target_frame_to_reference(
        target_data=target_data,
        target_align_coords=target_frame.alignment_vectors["coords"],
        ref_align_coords=ref_frame.alignment_vectors["coords"],
    )

    # 8. Show aligned target frame
    plt.imshow(target_frame_aligned[0], cmap="gray")
    plt.show()

    # 9. Calculate memory usage
    snapshot_after = tracemalloc.take_snapshot()
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 10. Calculate memory usage
    print("--- Memory Statistics ---")
    print(f"Current Active Memory : {current_bytes / (1024 ** 2):.2f} MiB")
    print(f"Peak Memory Reached   : {peak_bytes / (1024 ** 2):.2f} MiB")
    print("-" * 26)
    print("\nTop 10 Memory Differences (After vs Before):")
    for stat in snapshot_after.compare_to(snapshot_before, "lineno")[:10]:
        print(stat)
