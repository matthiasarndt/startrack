from pathlib import Path

from startrack.common.metadata import write_metadata_from_obj, read_metadata_into_obj


class ProjectMetadata:
    def __init__(self, working_directory: Path | str):
        self.metadata_path = Path(working_directory) / "project_metadata.json"
        self.ref_min_pixels: int | None = None
        self.target_min_pixels: int | None = None

    def load(self) -> "ProjectMetadata":
        if self.metadata_path.exists():
            read_metadata_into_obj(
                self,
                self.metadata_path,
                attributes=["ref_min_pixels", "target_min_pixels"],
            )
        return self

    def save(self) -> None:
        write_metadata_from_obj(
            self,
            self.metadata_path,
            attributes=["ref_min_pixels", "target_min_pixels"],
        )
