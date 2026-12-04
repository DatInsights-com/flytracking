## `connect_tracklets`

```python
connect_tracklets(video_path, out_dir, total_frames, overwrite)
```

Implemented in `connect_tracklets.py`, this stage attempts to join short tracklets into longer tracks. It reads the tracking and leftover-detection files; it does not read video frames directly.

### Inputs and output

It reads:

```text
{out_dir}/{video_basename}_tracking.json.gz
{out_dir}/{video_basename}_leftovers.json.gz
```

It writes:

```text
{out_dir}/{video_basename}_longtracks.json.gz
```

If the long-track file already exists and `overwrite=False`, the function returns without processing.

Each input tracking record is expected to contain:

```text
[x, y, axis_1, axis_2, orientation, tracklet_id, confidence]
```

Each output record is an array in this order:

```text
[x, y, axis_1, axis_2, orientation, tracklet_id, confidence, frame, long_track_id]
```

The `tracklet_id` identifies the original short track. `long_track_id` is the ID shared by tracklets the algorithm connects. The JSON stores arrays rather than named fields; downstream dataframe functions treat the final value as `track_id`.

### How it works

1. **Fill gaps inside existing tracklets.**  
   `linear_interpolate_tracklets` builds a dataframe and interpolates missing frames between each tracklet’s first and last observations. It does not extrapolate beyond those endpoints. Rows without valid `x` and `y` are removed.

2. **Estimate a movement scale.**  
   The function estimates a diffusion coefficient from the squared displacement between consecutive points, divided by elapsed frames and then by four. This provides a movement scale for evaluating possible connections.

3. **Turn eligible leftovers into candidate tracklets.**  
   Each leftover detection with confidence at least `0.2` becomes a one-detection tracklet with a new ID. This allows some detections missed by ByteTrack to be considered for reconnection.

4. **Build a connection-cost graph.**  
   `find_shortest_paths` and `calculate_dist_graph` score possible transitions from one tracklet’s end to another’s start. The cost reflects spatial distance, elapsed frames, confidence, tracklet length, and configured penalties for missed or duplicate detections. A Student-t-based displacement model is used with 11 degrees of freedom.

5. **Select paths and relabel tracklets.**  
   The implementation repeatedly searches for a shortest path from a source node to a destination node, collecting up to 50 paths. Tracklets in each selected path receive the first tracklet’s ID as their `long_track_id`. If two records then share the same frame and long-track ID, only the first is retained.

6. **Write per-frame results.**  
   The relabeled rows are grouped back into one list per frame and saved as compressed JSON.

The graph-building helpers and path search are in `find_shortest_paths` and `calculate_dist_graph`. Relabeling is handled by `relabel_tracklets_with_paths`.

### Configuration

The current settings are module constants, not function arguments:

- `MIN_OBJECT_CONFIDENCE = 0.2`: confidence cutoff for leftover detections.
- `PROB_NO_DETECTION = 0.01`: missed-detection probability used in scoring.
- `PROB_DOUBLE_DETECTION = 0.001`: duplicate-detection probability used in scoring.
- `T_DIST_DF = 11`: degrees of freedom for the displacement model.
- `MIN_PROB_THRESH = 0`: candidate-probability threshold; at this setting, the graph’s probability-based edge pruning is disabled.
- `N_TOP_PATH = 50`: maximum number of paths searched for.

### Important interpretation notes

A shared `long_track_id` means the algorithm selected a connection between the corresponding tracklets; it is an inferred identity, not a separately verified fly identity. Gaps *within* an input tracklet are interpolated here, but gaps *between* connected tracklets are not filled by this function. The downstream `tracks_to_dataframe` stage performs further interpolation.

The path costs are used internally and are not included in the output. For quality control, compare the resulting long-track visualization from `save_longtracks_movie` with the original video, especially around long time gaps or large spatial displacements.