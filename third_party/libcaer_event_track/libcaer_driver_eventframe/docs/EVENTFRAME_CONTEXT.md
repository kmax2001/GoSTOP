# libcaer_driver_eventframe — modification context

> Summary of a workspace forked from the upstream
> [`libcaer_driver`](https://github.com/ros-event-camera/libcaer_driver)
> (Bernd Pfrommer), modified to publish dense event **frames** (TimeSurfaces) over ROS
> in addition to the original event **stream** output.

## 1. Workspace layout

| Package | Role |
|---|---|
| `libcaer_vendor_eventframe` | Vendored libcaer C library (identical to upstream, renamed only) |
| `libcaer_driver_eventframe_msgs` | **New message package** — `msg/TimeSurface.msg` |
| `libcaer_driver_eventframe` | Driver node (core of the modification) |

The colcon workspace root is `third_party/libcaer_event_track`, with the packages sitting
directly at the root. `libcaer_vendor_eventframe` is built with `ament_vendor`, so if you
modify the libcaer subtree you must **commit `libcaer/` before building** for the change to
take effect.

## 2. Changes vs. upstream

- The `~/events` publisher (event stream, `event_camera_msgs/EventPacket`) is **kept as is**.
- A `~/events_rep` publisher (**TimeSurface** = event frame) is **added** next to it —
  a parallel output, not a replacement.
- All TimeSurface construction logic lives in [`src/driver.cpp`](../src/driver.cpp)
  (`src/message_converter.cpp` is unchanged upstream code).

### TimeSurface message spec ([msg/TimeSurface.msg](../../libcaer_driver_eventframe_msgs/msg/TimeSurface.msg))

- Dense `(H, W, C)` float32 tensor with `channels = 2 * n_bins`.
- `channel = 2 * bin_idx + polarity` (bin-major interleaved, `polarity` 0=OFF / 1=ON).
- Each cell holds the normalized timestamp `t_norm ∈ [0, 1]` of the **last** event that hit
  that (y, x, channel) within the time window.
- Row-major layout: `data[y * width * channels + x * channels + c]`.
- `window_start_us` / `window_end_us` are the sensor-timestamp bounds of the event batch
  that produced this frame.

### Publishing path (driver.cpp)

- [`polarityPacketCallback`](../src/driver.cpp): accumulates events into SoA buffers
  (`evBufX_/Y_/P_/Tus_`).
- **Timer-driven (default)** — [`tsTimerCallback`](../src/driver.cpp): a wall-timer with
  period `time_surface_window_us` swaps/drains the buffer, builds the TimeSurface, and
  publishes it. Frames are published at a fixed rate even with no events (all-zero frame).
- **Event-driven (legacy)** — [`computeAndPublishTimeSurface`](../src/driver.cpp): when a
  packet crosses the window boundary, it is split and published inside the callback.
- The computation mirrors `util/representations.py::TimeSurface` of the main repo:
  `t_norm=(t-t0)/(tN-t0)`, `bin=clamp(floor(t_norm*n_bins),0,nb-1)`,
  `out[y,x,2*bin+p]=max(out, t_norm)`.

## 3. Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `time_surface_enabled` | `true` | toggle `~/events_rep` publishing |
| `time_surface_window_us` | `3000` | time window = frame period (µs) |
| `time_surface_n_bins` | `5` | number of temporal bins (channels = 2×) |
| `time_surface_timer_driven` | `true` | fixed rate (true) vs. event-driven (false) |
| `time_surface_queue_size` | `10` | publisher QoS depth |
| `packet_interval_us` | `10000` | libcaer packet-flush interval (for low latency, e.g. 2500 → ~400 fps) |
| `aps_enabled` | `False` | APS grayscale frames (`~/image_raw`) on/off (DAVIS only) |

> **Note — keep `packet_interval_us` ≤ `time_surface_window_us`.**
> These are two independent clocks: `window_us` is the timer period producing frames
> (FPS = 1/window), while `packet_interval_us` is how often libcaer hands events to the
> driver (≈ lower bound on latency). If `packet_interval` > `window`, the FPS is preserved
> but events only arrive at the packet period, so **most frames come out empty (all-zero)**
> and the frames that do contain events carry a `packet_interval`-sized chunk — defeating
> the point of a small window and wasting bandwidth. With `packet_interval ≤ window`, every
> tick is filled with fresh events and everything behaves as expected.
> Example: `time_surface_window_us:=5000 packet_interval_us:=3000` → publish every 5 ms,
> each frame carrying the last 5 ms (≈1–2 packets) of events.

## 4. Published topics (default node name `event_camera`)

- `/event_camera/events_rep` — **TimeSurface (event frame) ← main output**
- `/event_camera/events` — original event stream
- `/event_camera/imu`, `/event_camera/image_raw`
- (added by this work) `/event_camera/events_rep_image` — RGB visualization of the TimeSurface

## 5. Added / changed by this work

### (a) Launch-parameter exposure
[`launch/driver_node.launch.py`](../launch/driver_node.launch.py) exposes the four
`time_surface_*` parameters and `packet_interval_us` via `DeclareLaunchArgument`, mapped
into the parameter dict (integers typed explicitly with
`ParameterValue(..., value_type=int)`).

### (b) TimeSurface → RGB visualization node
- [`src/timesurface_vis_node.py`](../src/timesurface_vis_node.py) — rclpy node.
  - Subscribes to `~/events_rep` (best_effort). The callback only **stores the latest
    message**; conversion/publishing happens on a **5 fps timer**, decoupling the
    hundreds-of-Hz input rate from the processing rate.
  - Ports `util/vis.py::time_surface_to_rgb` from the main repo verbatim. The msg `data`
    (H, W, C) is transposed to `(C, H, W)` before the call (the channel order `2*bin+p`
    matches the training pipeline, so no reordering is needed; `.copy()` guards against
    in-place modification).
  - Publishes a manually filled `sensor_msgs/Image` (rgb8) to avoid a cv_bridge
    dependency; the source header is preserved.
  - Parameters: `input_topic`, `output_topic`, `rate` (default 5.0).
- [`launch/timesurface_vis.launch.py`](../launch/timesurface_vis.launch.py) — dedicated launch file.
- Script added to `install(PROGRAMS)` in [`CMakeLists.txt`](../CMakeLists.txt).
- `rclpy` / `python3-numpy` added as `exec_depend` in [`package.xml`](../package.xml).

### Channel-order note (important)
driver.cpp, `TimeSurface.msg`, and the training-side `TimeSurface.convert` all use
`c = 2 * bin_idx + polarity` (bin-major interleaved) — **identically**. Hence the
visualization node only needs a transpose for `time_surface_to_rgb` to produce **the same
result** as the training pipeline.

## 6. Build / run / verify

```bash
# build (from the workspace root: third_party/libcaer_event_track)
colcon build --symlink-install --packages-select \
  libcaer_driver_eventframe_msgs libcaer_driver_eventframe
source install/setup.bash

# run the driver (parameter-override example)
ros2 launch libcaer_driver_eventframe driver_node.launch.py \
  time_surface_n_bins:=3 time_surface_window_us:=5000
ros2 param get /event_camera time_surface_n_bins        # -> 3
ros2 topic echo /event_camera/events_rep --no-arr       # channels == 6

# visualization node (5 fps)
ros2 launch libcaer_driver_eventframe timesurface_vis.launch.py
ros2 topic hz /event_camera/events_rep_image            # ~5 Hz
ros2 run rqt_image_view rqt_image_view /event_camera/events_rep_image
```
