# Build & Run Guide — `libcaer_event_track`

Step-by-step quickstart for building the event-camera driver + GoStop RL-gated
tracker, and for generating the `te.ts` model. For full details see
[`libcaer_driver_eventtrack/docs/GOSTOP_TRACKER.md`](libcaer_driver_eventtrack/docs/GOSTOP_TRACKER.md).

## A. Build the ROS 2 workspace

1. Install prerequisites:
   - NVIDIA GPU + CUDA toolkit (tested CUDA 12.x)
   - ROS 2 Humble (or newer) + `colcon`
   - PyTorch **2.5.1+cu121** (pip install; its bundled libtorch is used for the build)
   - Internet access at build time (`libcaer_vendor_eventframe` fetches libcaer from upstream)
2. Use this directory (`third_party/libcaer_event_track`) as the colcon workspace root
   (the four packages `libcaer_driver_eventframe_msgs`, `libcaer_vendor_eventframe`,
   `libcaer_driver_eventframe`, `libcaer_driver_eventtrack` live directly in it).
3. Locate your Python site-packages (the one that contains `torch/`):

   ```bash
   SITE=$(python3 -c 'import torch,os;print(os.path.dirname(os.path.dirname(torch.__file__)))')
   ```

4. Build:

   ```bash
   colcon build --packages-select libcaer_driver_eventframe_msgs libcaer_vendor_eventframe \
                                  libcaer_driver_eventframe libcaer_driver_eventtrack \
     --cmake-args \
       -DTorch_DIR=$SITE/torch/share/cmake/Torch \
       -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
       -DTORCH_CUDA_ARCH_LIST=7.5    # set to YOUR GPU's compute capability (8.6, 8.9, ...)
   ```

5. (Optional, faster inference) If you have `torch_tensorrt`, add:

   ```bash
   -DTORCHTRT_RUNTIME=$SITE/torch_tensorrt/lib/libtorchtrt_runtime.so
   ```

   Without it the configure step prints `torch_tensorrt NOT found -> using portable te_plain.ts`
   and the build still succeeds.

## B. Install the model files

1. Download the models bundle from the [`kmax2001/gostop`](https://huggingface.co/kmax2001/gostop)
   HuggingFace repo (`driver_models/` folder — the model files are not in the git repo).
2. Unpack it into the package's `models/` directory:

   ```
   libcaer_driver_eventtrack/models/
   ├── te_plain.ts        # target_encoder — portable TorchScript (no TensorRT needed)
   ├── tracker_rest.ts    # tracker forward (rest)
   ├── policy.ts          # RL policy (action + logits)
   ├── register_ref.ts    # reference-patch encoder (camera reference init)
   ├── d_ref.bin          # baked default reference (recomputed at runtime on init)
   ├── f_ref_mid.bin
   └── f_ref_squ.bin
   ```

3. `te.ts` (TensorRT engine) is optional — if present it is used instead of `te_plain.ts`.
   It is GPU-specific; build your own in section **D**.

## C. Run

1. Source the workspace and point the launch file at your torch install
   (same site-packages as in step A.3):

   ```bash
   source install/setup.bash
   export GOSTOP_SITE_PACKAGES=$SITE
   ```

2. Launch the composed driver + tracker (one container, intra-process, zero-copy):

   ```bash
   ros2 launch libcaer_driver_eventtrack gostop.launch.py
   ```

3. In another terminal, launch the visualization + click-to-reinit UI:

   ```bash
   ros2 launch libcaer_driver_eventtrack tracker_vis.launch.py
   ```

4. An OpenCV window shows the event TimeSurface with the tracked keypoint
   (green = fired, orange = accumulating). **Left-click** re-registers the reference
   patch at that point and resets the tracker's LSTM + accumulation stack.

## D. Generate `te.ts` (optional TensorRT engine, per-GPU)

`te.ts` is a TensorRT engine and is GPU-architecture + TensorRT-version specific,
so it must be built **on the target machine**.

1. Install the extra requirements on the target machine: `torch_tensorrt 2.5.0`,
   `tensorrt 10.3.0` (see [`libcaer_driver_eventtrack/tools/requirements-export.txt`](libcaer_driver_eventtrack/tools/requirements-export.txt)),
   plus the main repo (gostop) and its event checkpoint.
2. Point the tools at your gostop checkout:

   ```bash
   export GOSTOP_ROOT=/path/to/gostop
   ```

3. Make sure `event_weights_path` in the gostop eval config
   (`configs/eval_real_defaults_rl_forinfer.yaml`) points at the distributed checkpoint.
4. Run the regeneration script, writing directly into the installed models dir:

   ```bash
   cd libcaer_driver_eventtrack
   PYTHONNOUSERSITE=1 python3 tools/regen_te.py \
       <workspace>/install/libcaer_driver_eventtrack/share/libcaer_driver_eventtrack/models
   ```

   The script auto-detects the local GPU, traces the `target_encoder`, compiles it with
   torch_tensorrt (fp32), writes `te.ts`, and validates it against eager
   (`OK — te.ts valid` on success).

## E. (Maintainer) Regenerate the portable `te_plain.ts`

Needs only torch (no TensorRT). Same trace as `te.ts` but plain TorchScript, so it
runs on any CUDA GPU:

```bash
export GOSTOP_ROOT=/path/to/gostop
cd libcaer_driver_eventtrack
PYTHONNOUSERSITE=1 python3 tools/export_te_plain.py <out_dir>   # writes <out_dir>/te_plain.ts
```
