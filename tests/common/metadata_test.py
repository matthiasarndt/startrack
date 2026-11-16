import json

import pytest

from startrack.common.metadata import (
    read_metadata_into_obj,
    write_metadata_from_obj,
)


class MetadataObject:
    def __init__(self):
        self.name = "StarTrack"
        self.count = 3


def test_write_metadata_creates_parent_and_writes_selected_attributes(tmp_path):
    obj = MetadataObject()
    destination = tmp_path / "nested" / "metadata.json"

    write_metadata_from_obj(obj, destination, ["name", "missing"])

    assert json.loads(destination.read_text()) == {"name": "StarTrack"}


def test_write_metadata_serializes_non_json_values_as_strings(tmp_path):
    obj = MetadataObject()
    obj.location = tmp_path / "image.fits"
    destination = tmp_path / "metadata.json"

    write_metadata_from_obj(obj, destination, ["location"])

    assert json.loads(destination.read_text()) == {"location": str(obj.location)}


def test_read_metadata_updates_only_selected_attributes(tmp_path):
    source = tmp_path / "metadata.json"
    source.write_text(json.dumps({"name": "Updated", "count": 10, "extra": True}))
    obj = MetadataObject()

    result = read_metadata_into_obj(obj, source, ["name", "extra"])

    assert result is obj
    assert obj.name == "Updated"
    assert obj.count == 3
    assert obj.extra is True


def test_read_metadata_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Metadata file not found"):
        read_metadata_into_obj(MetadataObject(), tmp_path / "missing.json", ["name"])
