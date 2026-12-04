## `calculate_dist_graph`

`calculate_dist_graph` builds a directed weighted graph of possible connections between tracklets. Each tracklet contributes a node. Two extra nodes represent the beginning and end of the video: a virtual **source** and **destination**.

A candidate transition goes from one tracklet’s **end** to another’s **start**. The weight is a cost: lower-cost transitions are preferred. The function combines four matrices:

- **Spatial distance:** Euclidean distance in pixels between the end of one tracklet and the start of another.
- **Elapsed frames:** the number of frames between those endpoints. A positive gap means the next tracklet starts later; an overlap or same-frame transition is penalized separately.
- **Confidence:** based on tracklet mean confidence; higher confidence generally lowers the cost.
- **Detection count:** a term based on the number of detections in tracklets and the configured missed-detection probability.

The spatial term, calculated by `neg_log_p_dist2D`, uses a Student-t displacement model. Its scale comes from the estimated diffusion coefficient, in pixel-squared per frame, and its degrees of freedom are supplied as `df`.

Conceptually, the combined edge cost is:

```text
spatial negative-log score
+ confidence penalty
+ detection-count penalty
+ elapsed-frame penalty
```

For gaps longer than one frame, each additional missing frame adds a penalty based on `PROB_NO_DETECTION`. Transitions whose tracklets overlap in time, or whose endpoints are less than one frame apart, receive a penalty based on `PROB_DOUBLE_DETECTION`. These are costs, not hard temporal filters.

The function also adjusts the graph boundaries: the source has no incoming edges, the destination has no outgoing edges, and self-edges are removed. Importantly, the graph is passed as a dense matrix to SciPy’s shortest-path routine, where **zero means “no edge,” not “a free edge.”** The code uses zero values to remove edges, including impossible/infinite-cost edges.

## `find_shortest_paths`

`find_shortest_paths` takes that graph and repeatedly finds a minimum-cost path from the virtual source to the virtual destination.

Its steps are:

1. Sort the tracklet IDs and create a mapping between IDs and graph-node positions. The virtual source and destination are represented by `0` and `-1`.
2. Build the edge-cost matrix with `calculate_dist_graph`.
3. If `min_prob > 0`, remove edges whose cost exceeds `-log(min_prob)`, except edges into the destination. With the package’s default `MIN_PROB_THRESH = 0`, this filtering step is skipped.
4. Ask SciPy for shortest-path distances and predecessor nodes, then follow predecessors backward from the destination to reconstruct the least-cost path.
5. Remove the virtual source and destination from the returned path, leaving only its tracklet IDs.
6. Set the selected tracklets’ rows and columns to zero in the graph, which removes them from subsequent searches so the same tracklet is not reused.
7. Repeat until it has found `n_top` paths or cannot find another valid source-to-destination path.

It returns `(shortest_paths, shortest_costs)`. The paths contain tracklet IDs; the costs are their graph path costs. In the current caller, `connect_tracklets`, the paths are used for relabeling, but the costs are not saved to the output.

This is a repeated shortest-path procedure with tracklet removal, not a joint optimization over every possible collection of paths. The selected connections depend on the displacement model, confidence values, frame gaps, and module-level probability settings. Treat the resulting long-track identities as inferred associations and inspect them visually when connection quality matters.
