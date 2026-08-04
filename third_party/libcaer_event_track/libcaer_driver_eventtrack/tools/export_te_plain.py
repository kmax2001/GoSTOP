#!/usr/bin/env python3
# Export te_plain.ts — the PORTABLE (torch_tensorrt-free) target_encoder.
#
# te.ts is a TensorRT engine and is GPU-architecture + TRT-version specific, so it
# must be rebuilt per target GPU (see regen_te.py). te_plain.ts is plain TorchScript
# (torch.jit.trace of the same target_encoder) with IDENTICAL input/output, so it
# runs on ANY CUDA GPU with just libtorch — no torch_tensorrt / TensorRT needed.
# The C++ pipeline loads te.ts if present, else falls back to te_plain.ts.
#
# Ship te_plain.ts in the models bundle so users can run out-of-box; they may then
# optionally build te.ts on their own GPU for speed.
#
# Requirements: torch (matching the libtorch the driver links) + the gostop repo
# + event weights. torch_tensorrt/TensorRT are NOT needed here.
#
# Usage:
#   export GOSTOP_ROOT=/path/to/gostop          # the gostop checkout
#   PYTHONNOUSERSITE=1 python3 export_te_plain.py <out_dir>   # writes <out_dir>/te_plain.ts
import os, sys
import torch
import hydra
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/te_plain"
os.makedirs(OUT, exist_ok=True)
BT = os.environ.get("GOSTOP_ROOT")
if not BT or not os.path.isdir(BT):
    sys.exit("ERROR: set GOSTOP_ROOT to your gostop checkout, e.g.\n"
             "  export GOSTOP_ROOT=/path/to/gostop")
sys.path.insert(0, BT); os.chdir(BT)
import h5py, hdf5plugin  # noqa
pr = lambda *a: print(*a, flush=True)

pr(f"torch {torch.__version__} | GOSTOP_ROOT={BT}")

# --- load ONLY the model (no EC env) to get target_encoder ---
with initialize_config_dir(config_dir=os.path.join(BT, "configs"), version_base=None):
    cfg = compose(config_name="eval_real_defaults_rl_forinfer")
OmegaConf.set_struct(cfg, True)
with open_dict(cfg):
    cfg.model.representation = cfg.representation
model = hydra.utils.instantiate(cfg.model, _recursive_=False)
sd = torch.load(cfg.event_weights_path, map_location="cuda:0")["state_dict"]
sd = {k.replace("joint_encoder", "lstm_predictor"): v for k, v in sd.items()}
model.load_state_dict(sd, strict=False)
te = model.to("cuda").eval().target_encoder.eval()

# --- trace to plain TorchScript (no torch_tensorrt) ---
ex = torch.rand(1, 10, 62, 62, device="cuda")          # te input: (1,10,62,62)
with torch.no_grad():
    traced = torch.jit.trace(te, ex)
torch.jit.save(traced, os.path.join(OUT, "te_plain.ts"))

# --- validate vs eager ---
with torch.no_grad():
    o_eager = te(ex)
    o_ts = torch.jit.load(os.path.join(OUT, "te_plain.ts")).cuda()(ex)
d = (o_ts - o_eager).abs().max().item()
pr(f"saved {OUT}/te_plain.ts   out shape {tuple(o_ts.shape)}   max|ts-eager| = {d:.3e}")
pr("OK — te_plain.ts valid" if d < 1e-4 else "WARNING — unexpected deviation, check trace")
