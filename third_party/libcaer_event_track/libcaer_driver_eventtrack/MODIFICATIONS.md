# Modifications

This workspace is derived from the ROS 2 **libcaer_driver** for iniVation event
cameras (a successor to the UZH-RPG ROS 1 `rpg_dvs_ros` driver, using the
[ros-event-camera](https://github.com/ros-event-camera) message stack). It is
redistributed under the Apache License 2.0 (see [`LICENSE`](LICENSE)); the changes
below are provided in accordance with §4 of that license.

## Added on top of the upstream driver

- **Dense TimeSurface output (`libcaer_driver_eventframe`).** The driver additionally
  converts incoming event packets into a dense multi-channel TimeSurface
  representation and publishes it on `~/events_rep` (`TimeSurface` message in
  `libcaer_driver_eventframe_msgs`), matching the main repo's `time_surfaces_v2_5`
  encoding (channels = `2 * n_bins`).

- **GoStop RL-gated tracker (`libcaer_driver_eventtrack`).** A new package that
  runs the GoStop event-feature tracker in C++ as a composable node: an RL policy
  gates a heavy per-fire tracker, with live reference-patch initialization from the
  camera's APS grayscale frame and click-to-reinit.

  - The torch pipeline (`src/tracker/blinktrack_pipeline.cpp`) is an ABI=0 shared
    library behind a C ABI; the ABI=1 rclcpp component
    (`src/tracker/blinktrack_tracker_node.cpp`) dlopens it with `RTLD_DEEPBIND` so
    libtorch (pip wheel, ABI=0) and rclcpp (ABI=1) can coexist in one process.
  - A size-agnostic C++ `extract_glimpse` replaces the traced Python glimpse (which
    baked the trace-time image size) so cropping is correct at any camera resolution.
  - Model export/regeneration tools live in `tools/` (`regen_te.py`,
    `export_te_plain.py`). Model files themselves are distributed separately.

- **Visualization / tooling.** `src/timesurface_vis_node.py` (TimeSurface → RGB with
  keypoint overlay), `src/reinit_click_node.py` (OpenCV click-to-reinit), and
  associated launch files.

The upstream driver code (device handling, libcaer wrapper, parameters) is otherwise
unchanged. See [`docs/GOSTOP_TRACKER.md`](docs/GOSTOP_TRACKER.md) for build and
run instructions.
