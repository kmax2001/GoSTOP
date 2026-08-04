# GoStop C++ tracker (`libcaer_driver_eventtrack`)

A ROS 2 package that runs the **GoStop RL-gated event-feature tracker** in C++
(libtorch, optional TensorRT) as a composable node. It subscribes to the
`TimeSurface` stream published by `libcaer_driver_eventframe` (`~/events_rep`) and
publishes the tracked keypoint on `~/track`.

An RL policy decides per frame whether to *fire* (run the heavy tracker) or keep
*accumulating* events; the expensive `target_encoder` runs only on fire. The torch
pipeline lives in its own ABI=0 shared library behind a C ABI and is dlopen'd by the
ABI=1 rclcpp component with `RTLD_DEEPBIND` — the only way to co-host libtorch
(pip wheel, ABI=0) and rclcpp (ABI=1) in one process.

---

## 1. Prerequisites

- **NVIDIA GPU + CUDA toolkit** (tested CUDA 12.x). The tracker runs on CUDA.
- **ROS 2 Humble** or newer, `colcon`, and the `libcaer_driver_eventframe*` packages
  (shipped in this same workspace).
- A **libtorch / PyTorch install** (recommended **torch 2.5.1+cu121**). You will point
  `colcon` at this install with `-DTorch_DIR=...`, and the launch file must load the
  **same** torch libs at runtime (see §4).
- Internet access at build time — `libcaer_vendor_eventframe` fetches libcaer from
  upstream during the build.
- **Optional (speed):** `torch_tensorrt` + TensorRT (tested torch_tensorrt 2.5.0,
  tensorrt 10.3.0). Without them the tracker uses the portable `te_plain.ts` model.

> The model files (`.ts` / `.bin`) are **not** in the repo — they are distributed
> separately alongside the checkpoints (see §2).

---

## 2. Get the models

Download the models bundle from the [`kmax2001/gostop`](https://huggingface.co/kmax2001/gostop)
HuggingFace repo (`driver_models/` folder) and unpack it into the package's `models/` directory:

```
libcaer_driver_eventtrack/models/
├── te_plain.ts        # target_encoder — portable TorchScript (no TensorRT needed)
├── tracker_rest.ts    # tracker forward (rest)
├── policy.ts          # RL policy (action + logits)
├── register_ref.ts    # reference-patch encoder (camera reference init)
├── d_ref.bin          # baked default reference (overwritten at runtime on init)
├── f_ref_mid.bin      # baked default reference
└── f_ref_squ.bin      # baked default reference
```

Notes:
- `te_plain.ts` runs on any CUDA GPU. For maximum speed you can additionally build a
  GPU-specific TensorRT engine `te.ts` (see §6); when present it is used instead.
- The three `.bin` files are the reference the pipeline loads at startup. With
  `use_camera_reference:=true` (default) they are **recomputed in memory** from the
  first camera grayscale frame (and on every click-reinit), so they act as
  placeholders — but the pipeline requires them to exist at construction.

---

## 3. Build

```bash
# from the workspace root
SITE=$(python3 -c 'import torch,os;print(os.path.dirname(os.path.dirname(torch.__file__)))')

colcon build --packages-select libcaer_driver_eventframe_msgs libcaer_vendor_eventframe \
                               libcaer_driver_eventframe libcaer_driver_eventtrack \
  --cmake-args \
    -DTorch_DIR=$SITE/torch/share/cmake/Torch \
    -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DTORCH_CUDA_ARCH_LIST=7.5    # your GPU's compute capability, e.g. 8.6 / 8.9
# optional, only if you have torch_tensorrt and want the TRT te.ts path:
#   -DTORCHTRT_RUNTIME=$SITE/torch_tensorrt/lib/libtorchtrt_runtime.so
```

- If `torch_tensorrt` is not found the configure step prints
  `torch_tensorrt NOT found -> using portable te_plain.ts` and the build still succeeds.
- Set `-DTORCH_CUDA_ARCH_LIST` to your GPU's compute capability so Torch skips CUDA
  auto-detection (which would otherwise fail under this project's C++20 setting).

---

## 4. Runtime library path

The container process must find the torch (and, if used, tensorrt) shared libraries.
The tracker launch injects them onto `LD_LIBRARY_PATH`; tell it where your torch lives
with **`GOSTOP_SITE_PACKAGES`** — set it to the **same** site-packages whose
`torch/share/cmake/Torch` you passed as `-DTorch_DIR`:

```bash
export GOSTOP_SITE_PACKAGES=$SITE
```

The launch prepends the system `libstdc++` (`/usr/lib/x86_64-linux-gnu`) before the
conda one to avoid a `GLIBCXX` mismatch. The `pipeline_lib` and `model_dir` node
parameters are resolved automatically via ament — no manual paths needed.

> If you run nodes from a conda env, note conda may shadow the ROS `rclpy`; the viz
> nodes are forced onto `/usr/bin/python3` with `PYTHONNOUSERSITE=1` for this reason.

---

## 5. Run

Source the workspace, then launch the composed driver + tracker in one container
(intra-process, zero-copy):

```bash
source install/setup.bash
export GOSTOP_SITE_PACKAGES=$SITE

ros2 launch libcaer_driver_eventtrack gostop.launch.py use_rl:=true
```

In another terminal, the visualization + click-to-reinit UI:

```bash
ros2 launch libcaer_driver_eventtrack tracker_vis.launch.py
```

An OpenCV window shows the event TimeSurface with the tracked keypoint
(green = fired, orange = accumulating). **Left-click** re-registers the reference at
that point and resets the tracker's LSTM + accumulation stack.

Key launch arguments (`gostop.launch.py`):

| arg | default | meaning |
|---|---|---|
| `use_rl` | `true` | `true`: RL gates fire/accumulate; `false`: run the tracker every frame |
| `max_accum` | `64` | ring-buffer accumulation cap (drop oldest patch beyond N) |
| `init_x` / `init_y` | `-1` | initial keypoint (px); `<0` = image center |
| `time_surface_window_us` | `5000` | event-time span per TimeSurface frame (~training dt) |
| `time_surface_n_bins` | `5` | temporal bins; channels = `2*n_bins` (model needs 10) |

`use_camera_reference` is `true` by default: the reference patch is captured from the
first `~/image_raw` (APS) frame at the init point. Set it `false` to use the baked
`.bin` reference instead.

---

## 6. Optional: build a TensorRT engine for your GPU

`te_plain.ts` is portable but a TensorRT engine (`te.ts`) is faster. It is GPU-
architecture + TensorRT-version specific, so it must be built **on the target GPU**.
This step needs `torch_tensorrt` + TensorRT and the gostop repo + weights:

```bash
export GOSTOP_ROOT=/path/to/gostop      # your gostop checkout
export PYTHONNOUSERSITE=1
python3 tools/regen_te.py <workspace>/install/libcaer_driver_eventtrack/share/libcaer_driver_eventtrack/models
```

The script auto-detects the local GPU (you do not pass the SM/arch), traces the
`target_encoder`, compiles it with torch_tensorrt (fp32), writes `te.ts`, and
validates against eager. Make sure the gostop config's `event_weights_path`
points at the distributed checkpoint.

To (re)generate the portable `te_plain.ts` itself (maintainer step, needs only torch):

```bash
export GOSTOP_ROOT=/path/to/gostop
python3 tools/export_te_plain.py <out_dir>
```

Python deps for these tools are listed in [`tools/requirements-export.txt`](../tools/requirements-export.txt).
