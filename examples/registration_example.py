import tracemalloc
from pathlib import Path

from matplotlib import pyplot as plt

from startrack.frame.reference_frame import ReferenceFrame
from startrack.frame.target_frame import TargetFrame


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
    ref_frame = ReferenceFrame(
        frame_directory=data_directory,
        frame_name="L_0786_ISO800_90s__NA.NEF",
        n_alignment_stars=alignment_stars,
        min_pixels=750,
        verbosity=verbosity,
        binary_threshold=binary_threshold,
        blur_radius=blur_radius,
    ).generate()

    # 4. Calculate alignment vectors for reference frame
    ref_frame.compute_alignment_vectors()

    # 5. Register target frame
    target_frame = TargetFrame(
        frame_directory=data_directory,
        frame_name="L_0787_ISO800_90s__NA.NEF",
        n_alignment_stars=alignment_stars * 6,
        min_pixels=235,
        verbosity=verbosity,
        binary_threshold=binary_threshold,
        blur_radius=blur_radius,
    ).generate()

    # 6. Calculate alignment vectors for target frame
    target_frame.compute_alignment_vectors(ref_frame)

    # 7. Load target frame from disk and align
    target_data = target_frame.load_raw_data(colour="mono", bit_depth=8)
    target_frame_aligned = target_frame.align(
        target_data=target_data,
        ref_alignment_vectors=ref_frame.alignment_vectors,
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
