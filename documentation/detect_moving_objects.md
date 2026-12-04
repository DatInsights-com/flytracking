`detect_moving_objects` is the pipeline stage that turns a video into per-frame object detections. Here’s a more detailed, documentation-ready explanation.

## `detect_moving_objects`

```python
detect_moving_objects(video_path, out_dir, total_frames, overwrite)
```

The function is implemented in `fly_detection.py`. It expects a background image created by `create_background_image` at:

```text
{out_dir}/{video_basename}_background.png
```

It writes detections to:

```text
{out_dir}/{video_basename}_detection.json.gz
```

The function does not create `out_dir`; create it before calling this function. If the detection file already exists and `overwrite=False`, it returns without processing.

### What happens

1. **Prepare shared memory and workers.** The function reads the background image to get the frame dimensions, allocates shared memory for a circular frame buffer and a results array, and starts four worker processes. The results array is sized for `total_frames` frames and up to 50 objects per frame.

2. **Read and subtract video frames.** A capture thread reads up to `total_frames` frames, capped at the video’s reported frame count. It converts each frame to grayscale and subtracts it from the background. The resulting foreground image is passed to the workers. This means detection depends on a suitable background image and a stationary camera.

3. **Segment objects in each worker.** The worker calls `process_frame_detection`, which smooths the foreground image with a difference-of-Gaussians filter, thresholds it, and applies morphological cleanup. It finds contours and local maxima; when a contour contains multiple maxima, it attempts to split the merged region with watershed segmentation.

4. **Describe and filter detections.** Each retained contour is converted to a rotated rectangle. Its center, dimensions, orientation, and confidence are stored as:

   ```text
   [x, y, axis_1, axis_2, orientation, confidence]
   ```

   The center is in image pixels and orientation is in radians. The axes are scaled by the implementation; confidence is a statistical score based on the detection’s dimensions and intensity relative to other objects in the same frame. It should not be interpreted as a calibrated probability.

5. **Write compressed output.** After all workers finish, the function converts the results array into a list with one entry per requested frame and writes it as gzip-compressed JSON. Each frame entry is a list of detection records; frames with no detected objects have an empty list.

### Parameters

- `video_path`: Path to the source video.
- `out_dir`: Directory containing the background image and receiving the detection file.
- `total_frames`: Maximum number of frames to process and the number of frames allocated in the results array. If the video is shorter, later output entries remain empty.
- `overwrite`: If `False` and the detection output already exists, skip processing.

### Implementation notes

The segmentation and confidence calculations are in `process_frame_detection`; capture and worker handling are in `capture_worker` and `worker_process`.
