<div align="center">
<h1>GoStop (ECCV 2026)</h1>
<h3>GoStop: Reinforcement Learning for Adaptive Temporal Aggregation in Event-Based Feature Tracking</h3>

[Youngho Kim](https://github.com/kmax2001)<sup>1</sup>, Hoonhee Cho<sup>1</sup>, Jae-Young Kang<sup>1</sup>, Kuk-Jin Yoon<sup>1</sup>

<sup>1</sup> KAIST <!-- TODO: verify affiliations -->

[![Paper](https://img.shields.io/badge/arXiv-2607.15699-A42C25.svg)](https://arxiv.org/abs/2607.15699)
[![Weight](https://img.shields.io/badge/HuggingFace-<Weight>-F8D44E.svg)](https://huggingface.co/kmax2001/gostop)
[![DEFT](https://img.shields.io/badge/HuggingFace-<DEFT>-F8D44E.svg)](https://huggingface.co/datasets/kmax2001/DEFT)

![](./figure/overall_framework_v3.png)

</div>

## Abstract

Feature tracking plays a fundamental role in understanding scene motion and supports various downstream tasks. Event cameras, with their high temporal resolution and asynchronous sensing, enable low-latency and motion-robust perception, making them well-suited for feature tracking under fast and non-linear motion. However, existing event-based feature tracking methods rely on fixed heuristic rules based on hand-tuning for event accumulation. Such strategies fail to adapt to diverse motion dynamics, leading to degraded performance under abrupt motion changes or low-motion scenarios. In this paper, we model event accumulation as a sequential decision-making problem and introduce reinforcement learning (RL) framework to adaptively control the accumulation process for online event-based feature tracking. Our approach trains a RL agent that decides whether to continue accumulating events or to perform tracking inference based on motion cues. The proposed adaptive temporal agent enables dynamic adaptation to varying motion patterns without relying on hand-crafted rules. Furthermore, we introduce a Dynamic Event-based Tracking (DEFT) dataset with dynamic motion distributions to evaluate the robustness of the feature tracking. Extensive experiments demonstrate that integrating our plug-and-play framework to existing feature tracking methods consistently outperforms heuristic-based approaches, improving robustness under dynamic motion while offering a better balance between tracking accuracy and efficiency. Our project codes and datasets are available at https://github.com/kmax2001/GoSTOP

## Installation

Tested on Ubuntu 20.04/22.04 with Python 3.10 and CUDA 12.1.

**1. Create a conda environment:**

```bash
conda create -n gostop python=3.10 -y
conda activate gostop
```

**2. Install PyTorch (CUDA 12.1 build):**

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

**3. Install the remaining dependencies:**

```bash
pip install -r requirements.txt
```

## Pretrained Weights

Download the pretrained weights from [HuggingFace](https://huggingface.co/kmax2001/gostop) and place them under `weights/`:

```bash
huggingface-cli download kmax2001/gostop --local-dir weights --exclude "driver_models/*"
```

| File | Description |
|---|---|
| `blinktrack_rl_model.zip` / `blinktrack_rl_rms.pkl` | RL policy for **BT** + observation-normalization statistics |
| `dt_rl_model.zip` / `dt_rl_rms.pkl` | RL policy for **DT** + observation-normalization statistics |
| `BlinkTrack-Event.ckpt` | BT inner tracker checkpoint |
| `weights_mf.ckpt` | DT inner tracker checkpoint |

> Keep the `*_model.zip` / `*_rms.pkl` filename pairing — the rms path is derived from the
> policy path by suffix substitution.

## Data Preparation

All data lives under `datasets/` (paths in the configs resolve relative to the repo root, so
no path editing is needed; symlinks are fine, e.g. `ln -s /path/to/MultiTrack datasets/MultiTrack`).

```
datasets/
├── ec_subseq/      # EC benchmark subsequences
├── eds_subseq/     # EDS benchmark subsequences
├── gt_tracks/      # ground-truth tracks (*.gt.txt)
├── DEFT/           # our real-world DEFT benchmark
└── MultiTrack/     # synthetic training data (training only)
```

**Evaluation data.** Prepare the EC / EDS subsequences and ground-truth tracks following
[BlinkTrack](https://github.com/ColieShen/BlinkTrack) /
[deep_ev_tracker](https://github.com/uzh-rpg/deep_ev_tracker), and download our **DEFT**
benchmark from [HuggingFace](https://huggingface.co/datasets/kmax2001/DEFT):

```bash
huggingface-cli download kmax2001/DEFT --repo-type dataset --local-dir datasets/DEFT
mkdir -p datasets/gt_tracks && cp datasets/DEFT/gt_tracks/* datasets/gt_tracks/
```

**Training data (MultiTrack).** Download the MultiTrack dataset released by
[BlinkTrack](https://github.com/ColieShen/BlinkTrack)
([HuggingFace](https://huggingface.co/datasets/ColieShen/MultiTrack) /
[ModelScope](https://modelscope.cn/datasets/ColieShen/MultiTrack)) and unpack it to
`datasets/MultiTrack`. Then precompute the time-surface representations used for training:

```bash
python util/representations.py
```

This iterates over `datasets/MultiTrack/train` and generates the `time_surfaces_v2_5`
representation (480×640×10, dt=5, 20 ms) for every sequence. You can generate the event representation for test dataset after you download the test dataset.

## Evaluation

```bash
# BT + Ours
python evaluate_rl_infer.py eval_dataset=ec        # ec / eds / real (DEFT)

# DT + Ours
python evaluate_rl_infer.py eval_dataset=ec \
    model=dt_rl_forinfer \
    policy_model=raw_input_stacked_length_priv_small_patch \
    'policy_path=${code_root:}/weights/dt_rl_model.zip' \
    'event_weights_path=${code_root:}/weights/weights_mf.ckpt'
```


## Training

Train the RL gating policy (PPO) on MultiTrack, on top of a pretrained inner tracker:

```bash
python train_rl.py                        # add wandb_logging=False to disable W&B
```

The inner tracker is selected in `configs/train_defaults_rl.yaml`:

| `defaults.model` | `checkpoint_path` | `policy_model` |
|---|---|---|
| `blinktrack_rl` (BT) | `${code_root:}/weights/BlinkTrack-Event.ckpt` | `raw_input_stacked_length_priv` |
| `dt_rl` (DT) | `${code_root:}/weights/weights_mf.ckpt` | `raw_input_stacked_length_priv_small_patch` |



## Configuration

The project is configured with [hydra](https://hydra.cc). The main config files are:

| File | Used by |
|---|---|
| `configs/train_defaults_rl.yaml` | `train_rl.py` |
| `configs/eval_real_defaults_rl_forinfer.yaml` | `evaluate_rl_infer.py` |
| `configs/eval_real_defaults_rl.yaml` | `evaluate_rl.py` (offline evaluation + tracking videos) |



## Results

Feature Age (FA↑) / Expected Feature Age (EFA↑) on the conventional benchmarks:

| Method | EDS FA | EDS EFA | EC FA | EC EFA |
|---|---|---|---|---|
| DT | 0.549 | 0.451 | 0.795 | 0.787 |
| **DT + Ours** | **0.622** | **0.513** | **0.864** | **0.858** |
| BT | 0.568 | 0.474 | 0.833 | 0.819 |
| **BT + Ours** | **0.649** | **0.534** | 0.819 | 0.811 <!-- TODO: verify against paper --> |

## Real-Time ROS 2 Driver

`third_party/libcaer_event_track/` contains our modified iniVation camera driver: incoming
event packets are converted to dense TimeSurfaces on arrival and consumed by a C++
(libtorch / optional TensorRT) implementation of the RL-gated tracker with live
click-to-reinit. See
[`third_party/libcaer_event_track/README.md`](third_party/libcaer_event_track/README.md) for
build & run instructions.

## Acknowledgments

Our work stands on the shoulders of giants. We want to thank the following contributors for our code is based on:

- BlinkTrack
https://github.com/ColieShen/BlinkTrack
- Deep-Ev-Tracker
https://github.com/uzh-rpg/deep_ev_tracker

## Citation

If this work is helpful for your research, please consider citing the following BibTeX entry.

```
@misc{kim2026gostopreinforcementlearningadaptive,
      title={GoStop: Reinforcement Learning for Adaptive Temporal Aggregation in Event-Based Feature Tracking}, 
      author={Youngho Kim and Hoonhee Cho and Jae-Young Kang and Kuk-Jin Yoon},
      year={2026},
      eprint={2607.15699},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.15699}, 
}
```
