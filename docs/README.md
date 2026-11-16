# StarTrack

StarTrack processes astronomical light frames by detecting stars, registering
frames to a reference, integrating aligned frames, and optionally post-processing
the resulting images.

The Python package is located in `src/startrack`. When running from a checkout,
make sure `src` is on Python's import path (for example, configure `PYTHONPATH`
to include the repository's `src` directory).

The examples below use `pathlib.Path` and assume the required image files are
available in the specified directories.

## Project metadata

`ProjectMetadata` stores the reference and target pixel thresholds used by
registration. Its JSON file is named `project_metadata.json` in the working
directory.

```python
from pathlib import Path

from startrack.common.project_metadata import ProjectMetadata

working_directory = Path(r"C:\StarTrack")
metadata = ProjectMetadata(working_directory).load()

if metadata.ref_min_pixels is None:
    metadata.ref_min_pixels = 750
    metadata.target_min_pixels = 235
    metadata.save()
```

`load()` returns the metadata object. If its file does not exist, the threshold
values remain `None`. `save()` creates the working directory if needed and
writes the two threshold values.

## LightFrame

`LightFrame` loads and analyses one light frame. Call `generate()` to create its
star catalogue and frame shape. If `min_pixels` is omitted, the frame tunes that
threshold; provide it to use a known value instead.

```python
from pathlib import Path

from startrack.frames.light_frame import LightFrame

frame = LightFrame(
    frame_directory=Path(r"C:\StarTrack\images"),
    frame_name="light_0001.nef",
    n_alignment_stars=5,
    min_pixels=750,          # Optional; omitted to tune automatically
    binary_threshold=240,
    blur_radius=0,
).generate()

frame.compute_geometry_from_largest_star()
```

Required constructor arguments:

| Argument | Description |
|---|---|
| `frame_directory` | Directory containing the input image. |
| `frame_name` | Image filename. |
| `n_alignment_stars` | Target number of stars used when tuning `min_pixels`. |

Other `FrameConfig` options include `search_radius` (default `20`),
`crop_factor` (default `0.85`), `binary_threshold` (default `250`),
`blur_radius` (default `3`), `verbosity` (default `0`), and optional
`min_pixels`.

After generation, the frame exposes `min_pixels`, `n_stars`,
`pixels_in_stars`, `centroid_list`, `magnitude_list`, and `shape`. Geometry can
be calculated relative to the brightest star with
`compute_geometry_from_largest_star()` or a chosen catalogue index with
`compute_geometry_from_index_star(index)`. The largest-star method raises
`ValueError` if the catalogue is empty.

`load_data(colour, bit_depth)` loads frame pixels in channels-first order:

| `colour` | Returned shape |
|---|---|
| `"mono"` | `(1, height, width)` |
| `"rgb"` | `(3, height, width)` |
| `"rgb+mono"` | `(4, height, width)` with mono first |

Loading supports 8-bit and 16-bit image depths. Supported file formats are
NEF, JPG/JPEG, and PNG.

## FrameStack

`FrameStack` stores aligned frames in a NumPy memory-mapped file, with metadata
alongside it. Use `initialise_with_arguments()` to create a new stack or
`initialise_with_metadata()` to reopen an existing one.

```python
import numpy as np
from pathlib import Path

from startrack.frames.stack import FrameStack

stack = FrameStack.initialise_with_arguments(
    working_directory=Path(r"C:\StarTrack\work"),
    frame_list=["light_0001.nef", "light_0002.nef"],
    frame_shape=(3000, 4000),
    bit_depth=16,
    colours="rgb",
).create_for_writing()

frame_data = np.zeros((3, 3000, 4000), dtype=np.uint16)
stack.write_frame(0, frame_data)
stack.close()
```

The `colours` option is `"mono"`, `"rgb"`, or `"rgb+mono"`; it determines the
stack's channel count (1, 3, or 4). Frames use channels-first dimensions:
`(channels, height, width)`. Supported bit depths are 8, 16, 32, and 64.

By default, the data file is `registered_stack.dat` and metadata is
`registered_stack_metadata.json` in the working directory. `file_prefix` and
`file_type` can change the data filename. Reopen persisted stacks as follows:

```python
stack = FrameStack.initialise_with_metadata(
    Path(r"C:\StarTrack\work")
).open_for_reading()
try:
    first_frame = stack.memmap[0]
finally:
    stack.close()
```

Call `close()` when finished. `write_frame(index, frame_data)` requires a stack
opened for writing. Supply data with the configured `(channels, height, width)`
shape; values are stored in the stack's configured dtype.

## RegistrationEngine

`RegistrationEngine` detects a reference frame, determines alignment vectors,
and registers the other frames in parallel into a `FrameStack`.

```python
from pathlib import Path

from startrack.registration.engine import RegistrationEngine

engine = RegistrationEngine(
    data_directory=Path(r"C:\StarTrack\images"),
    working_directory=Path(r"C:\StarTrack\work"),
    ref_frame_name="light_0001.nef",  # Optional; defaults to first listed file
    alignment_stars=5,
    alignment_factor=6,
    binary_threshold=240,
    blur_radius=0,
    bit_depth=16,
    colours="rgb",
    max_cores=4,
)
engine.register_frames()
```

The data directory must contain at least two frame files. If
`ref_frame_name` is not supplied, the first file returned by the directory
listing is used as the reference.

Thresholds can be tuned automatically, or supplied together to skip tuning:

```python
engine = RegistrationEngine(
    data_directory=Path(r"C:\StarTrack\images"),
    working_directory=Path(r"C:\StarTrack\work"),
    ref_min_pixels=750,
    target_min_pixels=235,
)
engine.register_frames()
```

`ref_min_pixels` and `target_min_pixels` must either both be provided or both
be omitted. The target threshold is used with
`alignment_stars * alignment_factor` stars. Frames that fail registration are
reported and skipped; the reference frame is retained in the output stack.

## IntegrationEngine

`IntegrationEngine` opens the registered stack, integrates it in row chunks,
and saves TIFF outputs to `data_directory`.

```python
from pathlib import Path

from startrack.integration.engine import IntegrationEngine

engine = IntegrationEngine(
    data_directory=Path(r"C:\StarTrack\outputs"),
    working_directory=Path(r"C:\StarTrack\work"),
    chunk_size_gb=1,
    method="mean",
)
engine.integrate_frames()
```

`data_directory` receives the output images; `working_directory` contains the
registered stack. A zero chunk size is allowed and processes one image row per
chunk. `method` accepts `"mean"`, `"median"`, `"sigma_gamma_clipping"`, and
`"weighted_mean"`. Currently, mean and median perform aggregation; the sigma
gamma-clipping and weighted-mean implementations are placeholders.

Mono stacks produce `stacked_frame_mono.tiff` and
`processing_stacked_frame_mono.tiff`. RGB stacks produce the corresponding
`*_rgb.tiff` files. An `"rgb+mono"` stack produces both pairs. Output data is
scaled to 16-bit TIFF values.

## PostProcessor

`PostProcessor` loads the RGB TIFF named
`outputs/processing_stacked_frame_rgb.tiff` beneath `data_directory`. For
example, if integration writes to `C:\StarTrack\outputs`, pass
`data_directory=Path(r"C:\StarTrack")`. The processor operates on image
intensities in the 0–255 range. It
provides methods to align channel histograms, correct vignetting, neutralise
background colour, and boost dynamic range.

```python
from pathlib import Path

from startrack.post_processing.post_processor import PostProcessor

processor = PostProcessor(data_directory=Path(r"C:\StarTrack"))
processor.remove_vignette()
processor.align_channel_histogram()
processor.neutralise_background_colour()
processor.boost_dynamic_range(gamma=4)
processor.save_image_as_tiff()
```

The post-processing methods return the processor, so operations can also be
chained. `align_channel_histogram(green_weight=0.99)` accepts weights from
`0.0` to `1.0`. `boost_dynamic_range(gamma=4)` applies gamma adjustment.
Vignette removal and background neutralisation extract a background mask when
one has not already been created. `save_image_as_tiff()` writes
`outputs/processed_rgb.tiff`, clipping processed values to 0–255 and scaling
them to 16-bit.
