## `tracks_to_dataframe`

```python
tracks_to_dataframe(video_path, out_dir, overwrite)
```

Implemented in `processing_tracks.py`, this function converts the reconnected long-track JSON into a spatially calibrated pandas dataframe and saves it as a compressed Parquet file.

### Inputs and output

It reads:

```text
{out_dir}/{video_basename}_longtracks.json.gz
{out_dir}/{video_basename}_coordinates.json.gz
```

It writes:

```text
{out_dir}/{video_basename}_dataframe.parquet
```

If the Parquet file already exists and `overwrite=False`, it returns without recomputing. Run arena registration and `connect_tracklets` first so both input files are available.

### Transformations and calculations

1. **Load long-track records.**  
   The function interprets each JSON record as `[x, y, axis_1, axis_2, orientation, tracklet_id, confidence, frame, track_id]`. It removes `tracklet_id`, keeps the long-track ID as `track_id`, and assigns each record its frame number from its position in the per-frame JSON list.

2. **Convert image coordinates to arena coordinates.**  
   It reads the arena center from `ellipse_holes` in the coordinates file, subtracts that center from each position, then scales positions and axes using the fixed `PIXEL_SIZE = 0.1975` mm/pixel value.

3. **Rotate the arena so the selected odor hole is on the positive x-axis.**  
   The odor-hole coordinate is looked up using a token from the video filename. The function translates the odor hole relative to the arena center, then rotates fly positions and orientations to align that hole with positive x. After rotation, odor coordinates are represented as `[distance, 0]`.

4. **Calculate time and motion.**  
   Time is calculated as `frame * FRAME_DURATION`, where `FRAME_DURATION` is fixed at `1/20` seconds per frame. After sorting by track ID and frame, the function calculates forward differences for position, orientation, and axis lengths. Position differences produce `diff_x`, `diff_y`, and `speed`.

5. **Filter and interpolate tracks.**  
   Rows farther than `MAX_DIST_CENTER = 210` mm from the arena center are removed. For each remaining track, missing frame numbers between its first and last retained observations are inserted and interpolated. The `missing` field marks inserted rows, and their confidence is set to missing rather than interpolated.

6. **Add spatial measurements and save.**  
   The function calculates distance from the center and odor, plus velocity components projected toward the center and odor and their tangential magnitudes. It writes the resulting dataframe using gzip compression.

### Output columns

In addition to the original position, shape, orientation, confidence, frame, and track ID fields, the dataframe includes:

- `time`, `diff_x`, `diff_y`, `speed`
- `diff_orientation`, `diff_axis_1`, `diff_axis_2`
- `dist_center`, `scalar_vec_center`, `scalar_vec_center_tangent`
- `vec_odor_x`, `vec_odor_y`, `dist_odor`
- `scalar_vec_odor`, `scalar_vec_odor_tangent`
- `missing` for inserted interpolation rows

Positions and axes are in millimeters; time is in seconds; speed and the projected velocity components are in millimeters per second. Orientation is in radians. The first/last rows of a track may have missing forward-difference values because no next observation exists for the calculation.

### Important assumptions and caveats

- **Filename convention:** the function splits the video basename on underscores and uses the fourth component (`rep_name[3]`) to look up `hole_<component>`. That token must match a registered hole label.
- **Fixed calibration:** the pixel size and frame duration are constants, not read from video metadata. Results will be mis-scaled if the recording uses a different spatial scale or frame rate.
- **Interpolation is not raw tracking data:** inserted rows represent linear interpolation, not detections. Use `missing` and `confidence` to distinguish them.
- **Orientation differences do not wrap at the angle boundary:** `diff_orientation` is calculated as a plain difference, without correcting for wraparound near ±π.

The relevant conversion and derived-measurement logic is in `tracks_to_dataframe`.