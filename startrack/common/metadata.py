
import json
from pathlib import Path

from typing import Any


def write_metadata_from_obj(obj: Any, destination_path: str | Path, attributes: list[str]) -> None:

    path = Path(destination_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Extract only the specified attributes
    data = {attr: getattr(obj, attr) for attr in attributes if hasattr(obj, attr)}

    with open(path, "w") as f:
        json.dump(data, f, indent=4, default=str)

def read_metadata_into_obj(
    obj: Any,
    source_path: str | Path,
    attributes: list[str]
) -> Any:
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found at {path}")

    with open(path, "r") as f:
        data = json.load(f)

    for key in attributes:
        if key in data:
            setattr(obj, key, data[key])

    return obj
