import json

from startrack.common.project_metadata import ProjectMetadata


def test_project_metadata_initializes_path_and_default_values(tmp_path):
    metadata = ProjectMetadata(tmp_path)

    assert metadata.metadata_path == tmp_path / "project_metadata.json"
    assert metadata.ref_min_pixels is None
    assert metadata.target_min_pixels is None


def test_load_returns_instance_unchanged_when_file_is_missing(tmp_path):
    metadata = ProjectMetadata(tmp_path)

    assert metadata.load() is metadata
    assert metadata.ref_min_pixels is None
    assert metadata.target_min_pixels is None


def test_save_and_load_round_trip_metadata_values(tmp_path):
    metadata = ProjectMetadata(tmp_path)
    metadata.ref_min_pixels = 125
    metadata.target_min_pixels = 350

    metadata.save()
    loaded_metadata = ProjectMetadata(tmp_path).load()

    assert json.loads(metadata.metadata_path.read_text()) == {
        "ref_min_pixels": 125,
        "target_min_pixels": 350,
    }
    assert loaded_metadata.ref_min_pixels == 125
    assert loaded_metadata.target_min_pixels == 350


def test_load_ignores_unknown_metadata_fields(tmp_path):
    metadata_path = tmp_path / "project_metadata.json"
    metadata_path.write_text(
        json.dumps({"ref_min_pixels": 75, "unknown": "ignored"})
    )

    metadata = ProjectMetadata(tmp_path).load()

    assert metadata.ref_min_pixels == 75
    assert metadata.target_min_pixels is None
    assert not hasattr(metadata, "unknown")
