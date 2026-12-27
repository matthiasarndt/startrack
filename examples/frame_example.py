from pathlib import Path

from startrack.frame.frame import Frame


if __name__ == "__main__":

    project_directory = Path(__file__).resolve().parent
    data_directory = project_directory.parent.parent / "data" / "raw_data_m31"

    frame = Frame(
        verbosity=1,
        frame_directory=data_directory,
        frame_name="20210106200734 [ISO400] [60.2s] [f4.7] [288mm].NEF",
        n_alignment_stars=5,
    ).generate()

    frame.show()
