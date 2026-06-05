# FastDeRain Python R-Only Port

This folder contains a direct NumPy rewrite of the extracted FastDeRain core.
The public solver API still returns only the rain layer `R`, while the CLI now
produces:

- a grayscale rain-layer video
- a red overlay video on top of the original frames

## Main files

- `fastderain_r_only.py`: solver and simple CLI
- `__init__.py`: package export

## Core API

```python
from fastderain_r_only import FastDeRainOptions, fastderain_extract_r

rain = fastderain_extract_r(video_tensor, FastDeRainOptions())
```

Expected input:

- grayscale rainy video tensor with shape `H x W x T`
- values may be in `[0, 1]` or `[0, 255]`

Returned output:

- rain layer `R` only

## CLI example

```bash
python Rain_extract_new/python_r_only/fastderain_r_only.py ^
  --input "path/to/rainy_video.mp4" ^
  --output "path/to/rain_layer.mp4" ^
  --overlay-output "path/to/rain_overlay.mp4" ^
  --window-frames 16 ^
  --overlap-frames 4
```

## Windowed processing

The CLI no longer loads the whole video into memory.

Instead, it:

- reads a short frame window
- runs FastDeRain on that chunk
- writes the non-overlapping part
- keeps the tail overlap for the next chunk

This reduces peak memory usage and makes long videos safer to process.

## Overlay output

The overlay video uses the original frame as the base image and blends in red
according to the rain-layer value `R`:

- larger `R` -> deeper red
- smaller `R` -> lighter red

You can adjust the intensity with:

- `--overlay-strength`

## Notes

- the solver itself still operates on one chunk tensor at a time
- the default overlay path is derived automatically when `--overlay-output` is omitted
