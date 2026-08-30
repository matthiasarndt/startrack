import os
import tracemalloc
from pathlib import Path
from StarTrack import LightFrame

def main():

    tracemalloc.start()

    run_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = Path(run_dir) / "test_data"

    verbosity = 3
    light = LightFrame(
        frame_directory=data_dir,
        frame_name="L_0173.jpg",
        verbosity=verbosity,
        star_detect_pixels=30.5,
        threshold=231,
    )
    light.process()

    # Memory profiling
    snapshot = tracemalloc.take_snapshot()
    for stat in snapshot.statistics("lineno")[:10]:
        print(stat)
    top_stats = snapshot.statistics("lineno")
    total = sum(stat.size for stat in top_stats)
    print(f"\nTotal memory allocated (tracemalloc): {total / (1024**2):.2f} MiB")

if __name__ == "__main__":

    main()