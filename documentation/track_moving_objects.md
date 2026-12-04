## `track_moving_objects`

```python
track_moving_objects(video_path, out_dir, total_frames, overwrite)
```

Implemented in `fly_tracking.py`, this stage associates the detections from `detect_moving_objects` across frames. It creates **tracklets**—short, continuous tracks—and saves detections that were not matched to a track separately.

### Inputs and outputs

The function reads:

```text
{out_dir}/{video_basename}_detection.json.gz
```

It writes:

```text
{out_dir}/{video_basename}_tracking.json.gz
{out_dir}/{video_basename}_leftovers.json.gz
```

If both output files exist and `overwrite=False`, it skips processing. It does not read the video itself; it processes the detection JSON generated earlier. The output directory and detection file must already exist.

### How it works

The function creates a ByteTrack tracker, then processes the detection list one frame at a time:

1. It converts each detection from `[x, y, axis_1, axis_2, orientation, confidence]` into the fields expected by the local `Detections` adapter: the first five values, confidence, and a class value of `0`.
2. It passes that frame’s detections to `tracker.update(...)`. ByteTrack maintains its own tracking state between calls and returns detections assigned track IDs.
3. For frames with tracker output, the function uses a Hungarian assignment (`linear_sum_assignment`) to match returned tracks back to that frame’s original detections. Any original detections not selected by this assignment are saved as leftovers.
4. If the tracker returns no two-dimensional result, all detections for that frame are recorded as leftovers.
5. After processing, it writes both per-frame result lists as gzip-compressed JSON.

The Hungarian assignment here is used to identify **leftovers**, not to perform the main frame-to-frame tracking. The association across frames is handled by ByteTrack.

### Output records

A tracking record contains seven values:

```text
[x, y, axis_1, axis_2, orientation, tracklet_id, confidence]
```

These are stored in a list for each frame. `tracklet_id` is the ByteTrack ID for that short track; it is not necessarily a permanent fly identity. The leftovers file uses the original six-value detection records:

```text
[x, y, axis_1, axis_2, orientation, confidence]
```

An empty per-frame list means no objects were tracked in that frame; it does not necessarily mean the source frame contained no detections.

### Configuration and practical details

Tracker settings are module-level constants, not arguments to the function. They include the tracker type (`bytetrack`) and thresholds such as `NEW_TRACK_THRESH`, `MATCH_THRESH`, and `TRACK_BUFFER`. The function’s `total_frames` should match the detection file’s frame count: it indexes the detection list for each requested frame.

One detail to be aware of: leftover matching uses Euclidean distances across the first five detection fields—position, axes, and orientation—then assigns matches with the Hungarian algorithm. The code applies no explicit maximum-distance cutoff to this matching step.

This function does not generate a video. Use `save_tracking_movie` to visualize its output. The end-to-end ordering is detection → tracking → tracklet connection; see `connect_tracklets` for the next stage.