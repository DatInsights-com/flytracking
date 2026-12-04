# Flytracking

## Overview

`flytracking` is a Python package for detecting flies in fixed-arena video, tracking detections across frames, reconnecting fragmented tracks, and producing analysis tables and visual summaries. Its processing stages are implemented in `fly_detection.py`, `fly_tracking.py`, `connect_tracklets.py`, and `processing_tracks.py`.

The workflow is designed around a stationary camera and a particular arena layout. It creates a background image, registers the arena’s markers and holes, detects moving objects, tracks them, reconnects track fragments, and derives measurements. The registration stage depends on the calibration images in `patterns/`.

## Processing workflow

Run the stages in this order:

1. **Create a background image.** Samples video frames and averages them into a grayscale background.
2. **Register the arena.** Uses the tag templates and hole pattern to identify the plate and estimate the arena center and hole coordinates.
3. **Detect moving objects.** Subtracts each grayscale frame from the background, segments foreground regions, splits merged regions where possible, and estimates ellipse-like detections.
4. **Track detections.** Passes detections to Ultralytics’ ByteTrack tracker and saves any detections not assigned to a track.
5. **Connect tracklets.** Estimates which short tracks may belong to the same fly and assigns a shared long-track ID.
6. **Create analysis outputs.** Converts long tracks to a Parquet dataframe and generates trace and summary plots.
7. **Optionally create movies.** Saves annotated detection, tracking, and long-track videos.

The command-line workflow is in `run_fly_tracker.py`. It runs these stages with a maximum of 18,000 frames, samples up to 1,000 frames for the background, and has movie generation disabled by default.

## Installation and imports

The package metadata is in `setup.py`; the declared dependencies include NumPy, pandas, SciPy, OpenCV, Ultralytics, plotnine, and `lap`.

## Public API

The package exports these functions from its `__init__.py` files:

| Function | Purpose |
|---|---|
| `create_background_image(video_path, out_dir, nb_frames, total_frames, overwrite)` | Create the mean grayscale background. |
| `register_background_coordinates(video_path, out_dir, overwrite)` | Detect plate identity, arena center, and hole coordinates. |
| `detect_moving_objects(video_path, out_dir, total_frames, overwrite)` | Detect foreground objects frame by frame. |
| `save_detection_movie(video_path, out_dir, total_frames, overwrite)` | Render detections over the video. |
| `track_moving_objects(video_path, out_dir, total_frames, overwrite)` | Associate detections into short tracklets. |
| `save_tracking_movie(video_path, out_dir, total_frames, max_history, overwrite)` | Render tracked objects and recent trails. |
| `connect_tracklets(video_path, out_dir, total_frames, overwrite)` | Reconnect tracklets into long tracks. |
| `save_longtracks_movie(video_path, out_dir, total_frames, max_history, overwrite)` | Render the reconnected long tracks. |
| `load_results_to_df(video_path, out_dir, data_type)` | Load a compressed JSON result into a pandas dataframe. |
| `tracks_to_dataframe(video_path, out_dir, overwrite)` | Convert long tracks to a spatially calibrated Parquet dataframe. |
| `plot_longtracks_summary(video_path, out_dir, overwrite)` | Save trace and summary plots. |

A typical call sequence is:

```python
from fly_tracking import (
    create_background_image,
    register_background_coordinates,
    detect_moving_objects,
    track_moving_objects,
    connect_tracklets,
    tracks_to_dataframe,
    plot_longtracks_summary,
)

video_path = "input/video.mp4"
out_dir = "output"
total_frames = 18_000
overwrite = False

create_background_image(video_path, out_dir, nb_frames=1_000,
                        total_frames=total_frames, overwrite=overwrite)
register_background_coordinates(video_path, out_dir, overwrite)
detect_moving_objects(video_path, out_dir, total_frames, overwrite)
track_moving_objects(video_path, out_dir, total_frames, overwrite)
connect_tracklets(video_path, out_dir, total_frames, overwrite)
tracks_to_dataframe(video_path, out_dir, overwrite)
plot_longtracks_summary(video_path, out_dir, overwrite)
```

The output directory should exist before calling the stages. With `overwrite=False`, many stages return early when their expected output file already exists; they do not check whether that file was produced from the same video or settings.

## Detection and tracking behavior

### Background and arena registration

`create_background_image` converts sampled frames to grayscale and averages them. The background is intended to represent the static arena; camera movement or substantial background changes can affect subsequent detection.

`register_background_coordinates` matches the calibration tag images to identify the plate, then searches for six hole-pattern matches within a mask. It writes the resulting plate ID, fitted ellipse, and labeled hole coordinates. The pattern images and mask are specific to the expected arena geometry.

### Object detection

Detection uses the difference between the background and the current grayscale frame, followed by difference-of-Gaussians filtering, thresholding, and morphological cleanup. Contours with multiple local maxima are split using watershed segmentation. Each retained region is converted to an ellipse-like object with a confidence score based on how unusual its dimensions and intensity are relative to other detections in that frame.

The detection data is stored per frame. Each object has six values:

```text
[x, y, axis_1, axis_2, orientation, confidence]
```

`x` and `y` are image coordinates; orientation is in radians. Confidence is calculated from a Mahalanobis distance and is used later when deciding whether leftover detections can form tracklets.

### Tracking and tracklet connection

`track_moving_objects` uses ByteTrack to associate detections over time. Its thresholds and tracker settings are module constants in `fly_tracking.py`, rather than parameters exposed by the public function.

`connect_tracklets` interpolates short gaps within existing tracklets, estimates a diffusion coefficient from tracked motion, and builds a directed graph of possible connections between tracklet ends and starts. Edge costs incorporate spatial displacement, elapsed frames, confidence, and configured probabilities for missed or duplicate detections. Shortest paths are selected to form long tracks. Leftover detections below the configured confidence threshold are excluded from this connection step.

## Generated files

For a video named `example.mp4`, files are named using the video basename (without its extension) and written to `out_dir`.

| Output | Description |
|---|---|
| `example_background.png` | Mean grayscale background. |
| `example_background_registered.png` | Background with detected registration features annotated. |
| `example_coordinates.json.gz` | Plate ID, fitted arena ellipse, and labeled hole coordinates. |
| `example_detection.json.gz` | Per-frame detections. |
| `example_tracking.json.gz` | Per-frame tracked objects and tracklet IDs. |
| `example_leftovers.json.gz` | Detections not assigned to a tracker output. |
| `example_longtracks.json.gz` | Per-frame results after tracklet reconnection. |
| `example_dataframe.parquet` | Spatially calibrated long-track measurements. |
| `example_detection.mp4` | Optional detection visualization. |
| `example_tracking.mp4` | Optional short-track visualization. |
| `example_longtracks.mp4` | Optional long-track visualization. |
| `example_longtracks_traces.png` | Trace facets for sufficiently long tracks. |
| `example_longtracks_summary.png` | Motion and track summary plots. |

The JSON files are gzip-compressed JSON. The video outputs are written using OpenCV’s `avc1` codec.

## Dataframes and units

`load_results_to_df` accepts `data_type` values `detection`, `leftovers`, `tracking`, or `longtracks`. It adds a `frame` column and derives frame-to-frame differences, per-frame displacement, and cumulative distance. For tracked results, calculations are grouped by track ID.

`tracks_to_dataframe` reads the registration coordinates and long-track JSON. It converts image positions and ellipse axes to millimeters using the fixed `PIXEL_SIZE` constant (`0.1975 mm/px`), and converts frame numbers to seconds using the fixed `FRAME_DURATION` (`1/20 s`). It also rotates coordinates so the selected odor hole lies on the positive x-axis, filters positions outside the configured arena radius, and interpolates gaps within each track.

The resulting Parquet table includes position, orientation, axes, confidence, frame, track ID, time, speed, distance from center and odor, and velocity components projected toward the center and odor. These units and transformations are fixed in the implementation; confirm that the video resolution, frame rate, arena scale, and odor-hole naming match those assumptions before interpreting measurements.

The filename is also used to select the odor hole: the implementation takes the fourth underscore-separated component of the video basename. The component must match a registered hole label for this step to work as intended.

## Summary plots

`plot_longtracks_summary` produces a trace plot and a multi-panel summary. It limits the trace and summary data to tracks present for more than 25% of the analyzed frame range. The summary includes track presence over time, gaps, cumulative distance, smoothed speed, distributions of speed/orientation/axes, mean-squared displacement, and velocity autocorrelation.

## Batch processing

`generate_slurm_jobs.py` creates Slurm job scripts for recursively discovered `.mp4` files. Its cluster paths, environment activation, partition, and resource settings are hard-coded for a particular HPC setup, so review those values before using it elsewhere.

## Operational considerations

- Use fixed-camera videos with the expected arena and calibration markers.
- Run stages in order; later stages read files produced by earlier ones.
- Keep the video basename consistent across reruns, or use separate output directories to avoid reusing stale intermediate files.
- Ensure the requested frame count is compatible with the video length and the allocated resources. Detection allocates shared memory proportional to the frame count and number of possible objects per frame.
- Validate the scale, frame rate, filename convention, and registration output before relying on physical measurements.
