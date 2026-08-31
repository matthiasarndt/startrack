import tracemalloc
from pathlib import Path
from StarTrack import LightFrame


def main():
    # 1. Start tracking with deeper frame depth for accurate call-stack traces
    tracemalloc.start(10)

    run_dir = Path(__file__).resolve().parent.parent
    data_dir = run_dir / "test_data"
    verbosity = 1

    # Take a baseline snapshot before work begins
    snapshot_before = tracemalloc.take_snapshot()

    # 2. Run target workload
    light = LightFrame(
        frame_directory=data_dir,
        frame_name="L_0173.jpg",
        verbosity=verbosity,
        star_detect_pixels=30.5,
        threshold=231,
    )
    light.process()

    # 3. Get accurate current & peak memory statistics
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    snapshot_after = tracemalloc.take_snapshot()

    tracemalloc.stop()

    print(f"--- Memory Statistics ---")
    print(f"Current Active Memory : {current_bytes / (1024 ** 2):.2f} MiB")
    print(f"Peak Memory Reached   : {peak_bytes / (1024 ** 2):.2f} MiB")
    print("-" * 26)

    # 4. Display net memory gain/loss line-by-line
    top_diffs = snapshot_after.compare_to(snapshot_before, "lineno")
    print("\nTop 10 Memory Differences (After vs Before):")
    for stat in top_diffs[:10]:
        print(stat)


if __name__ == "__main__":
    main()