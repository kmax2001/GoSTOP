import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict
from scipy.ndimage import gaussian_filter1d
import argparse
import sys
import os

parser = argparse.ArgumentParser(description="Feature tracking GT pose-change visualizer")
parser.add_argument("txt_file", nargs="?",
                    default=os.path.join(os.path.dirname(__file__), "gt_tracks.txt"),
                    help="path to the GT txt file (default: gt_tracks.txt)")
parser.add_argument("--save", type=str, default=None,
                    help="output PNG path (shown on screen if omitted)")
parser.add_argument("--fig2only", action="store_true",
                    help="save only fig2 (mean displacement)")
parser.add_argument("--sigma", type=float, default=0.01,
                    help="Gaussian smoothing sigma in seconds (default: 0.01)")
args = parser.parse_args()

tracks = defaultdict(list)  # {track_id: [(t, x, y), ...]}

with open(args.txt_file, "r") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        track_id = int(parts[0])
        t        = float(parts[1])
        x        = float(parts[2])
        y        = float(parts[3])
        tracks[track_id].append((t, x, y))

if not tracks:
    print("No data. Check the file path:", args.txt_file)
    sys.exit(1)

track_ids = sorted(tracks.keys())
n_tracks  = len(track_ids)
print(f"number of tracks: {n_tracks}  (IDs: {track_ids})")

def compute_changes(data):
    data = np.array(data)        # (N, 3)  [t, x, y]
    t = data[:, 0]
    x = data[:, 1]
    y = data[:, 2]

    dt = np.diff(t)
    dx = np.diff(x)
    dy = np.diff(y)

    dt_safe = np.where(dt == 0, 1e-9, dt)

    vx     = dx / dt_safe          # pixel/sec
    vy     = dy / dt_safe
    speed  = np.sqrt(vx**2 + vy**2)
    angle  = np.degrees(np.arctan2(vy, vx))   # -180 ~ 180

    t_mid = (t[:-1] + t[1:]) / 2

    disp_frame = np.sqrt(dx**2 + dy**2)

    disp_cumul = np.sqrt((x - x[0])**2 + (y - y[0])**2)

    return {
        "t": t, "x": x, "y": y,
        "t_mid": t_mid,
        "dx": dx, "dy": dy,
        "vx": vx, "vy": vy,
        "speed": speed,
        "angle": angle,
        "displacement": disp_frame,
        "disp_frame": disp_frame,
        "disp_cumul": disp_cumul,
    }

results = {tid: compute_changes(tracks[tid]) for tid in track_ids}

cmap   = plt.get_cmap("tab10")
colors = {tid: cmap(i % 10) for i, tid in enumerate(track_ids)}

# ════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════
fig1, ax1 = plt.subplots(figsize=(8, 7))
for tid in track_ids:
    r  = results[tid]
    ax1.plot(r["x"], r["y"], color=colors[tid], lw=1.5, label=f"Track {tid}")
    ax1.scatter(r["x"][0],  r["y"][0],  color=colors[tid], marker="o", s=60, zorder=5)
    ax1.scatter(r["x"][-1], r["y"][-1], color=colors[tid], marker="X", s=80, zorder=5)

ax1.set_xlabel("X (pixel)")
ax1.set_ylabel("Y (pixel)")
ax1.set_title("Feature Trajectories (○=start, ✕=end)")
ax1.legend(fontsize=8, ncol=2)
ax1.invert_yaxis()
ax1.grid(True, alpha=0.3)
ax1.set_aspect("equal")
fig1.tight_layout()

# ════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════

def _make_common(key_t, key_d):
    """Average only over tracks that have data at each time step (nanmean)."""
    t_min = min(results[tid][key_t][0]  for tid in track_ids)
    t_max = max(results[tid][key_t][-1] for tid in track_ids)
    n     = max(len(results[tid][key_t]) for tid in track_ids)
    t_c   = np.linspace(t_min, t_max, n)
    rows = []
    for tid in track_ids:
        t_tid = np.array(results[tid][key_t])
        d_tid = np.array(results[tid][key_d])
        row = np.interp(t_c, t_tid, d_tid)
        row[t_c < t_tid[0]]  = np.nan
        row[t_c > t_tid[-1]] = np.nan
        rows.append(row)
    mat  = np.array(rows)
    mean = np.nanmean(mat, axis=0)
    dt_c    = np.diff(t_c)
    dt_safe = np.where(dt_c == 0, 1e-9, dt_c)
    spd     = np.abs(np.diff(mean)) / dt_safe
    thresh  = np.nanmax(spd) * 0.05
    active  = np.where(spd > thresh)[0]
    i0 = active[0]  if len(active) > 0 else 0
    i1 = min(n - 1, active[-1] + 2) if len(active) > 0 else n - 1
    t_rel = t_c[i0:i1+1] - t_c[i0]
    return t_rel, mean[i0:i1+1]

t_rel_c, mean_c = _make_common("t",     "disp_cumul")
t_rel_f, mean_f = _make_common("t_mid", "disp_frame")

from scipy.ndimage import gaussian_filter1d
if args.sigma > 0:
    dt_mean   = np.mean(np.diff(t_rel_f)) if len(t_rel_f) > 1 else 0.04
    sigma_pts = max(1.0, args.sigma / dt_mean)
    mean_f_smooth = gaussian_filter1d(mean_f, sigma=sigma_pts)
else:
    mean_f_smooth = mean_f

Y_MAX = 37

def _shade_overflow(ax, t, vals, y_max):
    """Highlight contiguous spans where vals > y_max with a translucent red background."""
    over = vals > y_max
    in_span = False
    t_start = None
    for i, flag in enumerate(over):
        if flag and not in_span:
            t_start = t[i]
            in_span = True
        elif not flag and in_span:
            ax.axvspan(t_start, t[i], color="red", alpha=0.15, linewidth=0)
            in_span = False
    if in_span:
        ax.axvspan(t_start, t[-1], color="red", alpha=0.15, linewidth=0)

fig2a, ax2a = plt.subplots(figsize=(8, 5))
ax2a.plot(t_rel_c, mean_c, color="steelblue", lw=2.5)
ax2a.set_xlabel("Time (s)", fontsize=20)
ax2a.set_ylabel(r"Cumulative displacement  $\sqrt{\Delta x^2 + \Delta y^2}$  (pixel)", fontsize=12)
ax2a.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
ax2a.set_ylim(bottom=0, top=Y_MAX)
ax2a.tick_params(axis="both", labelsize=19)
ax2a.set_xticklabels([])
ax2a.grid(True, alpha=0.3)
fig2a.tight_layout()

fig2b, ax2b = plt.subplots(figsize=(8, 5))
ax2b.plot(t_rel_f, mean_f_smooth, color="tomato", lw=2.5)
ax2b.set_xlabel("Time (s)", fontsize=20)
ax2b.yaxis.set_major_locator(plt.MaxNLocator(nbins=4))
ax2b.set_ylim(bottom=0, top=Y_MAX)
ax2b.tick_params(axis="both", labelsize=19)
ax2b.set_xticklabels([])
ax2b.grid(True, alpha=0.3)
fig2b.tight_layout()

fig2 = fig2a

# ════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════
rows  = n_tracks
fig3  = plt.figure(figsize=(14, 3.2 * rows))
gs    = gridspec.GridSpec(rows, 4, figure=fig3, hspace=0.55, wspace=0.35)

for i, tid in enumerate(track_ids):
    r   = results[tid]
    col = colors[tid]
    tm  = r["t_mid"]

    ax_dx = fig3.add_subplot(gs[i, 0])
    ax_dy = fig3.add_subplot(gs[i, 1])
    ax_sp = fig3.add_subplot(gs[i, 2])
    ax_an = fig3.add_subplot(gs[i, 3])

    ax_dx.plot(tm, r["dx"], color=col, lw=1.2)
    ax_dx.axhline(0, color="gray", lw=0.6, ls="--")
    ax_dx.set_title(f"Track {tid}  Δx")
    ax_dx.set_ylabel("pixel / frame")

    ax_dy.plot(tm, r["dy"], color=col, lw=1.2)
    ax_dy.axhline(0, color="gray", lw=0.6, ls="--")
    ax_dy.set_title(f"Track {tid}  Δy")

    ax_sp.plot(tm, r["speed"], color=col, lw=1.2)
    ax_sp.set_title(f"Track {tid}  Speed")
    ax_sp.set_ylabel("pixel / sec")

    ax_an.plot(tm, r["angle"], color=col, lw=1.2, alpha=0.85)
    ax_an.axhline(0, color="gray", lw=0.6, ls="--")
    ax_an.set_ylim(-185, 185)
    ax_an.set_title(f"Track {tid}  Direction")
    ax_an.set_ylabel("degrees")

    for ax in (ax_dx, ax_dy, ax_sp, ax_an):
        ax.grid(True, alpha=0.25)
        if i == rows - 1:
            ax.set_xlabel("Time (s)")

fig3.suptitle("Pose Change per Track  (Δx, Δy, Speed, Direction)", fontsize=14)

# ════════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════════
fig4, ax4 = plt.subplots(figsize=(12, 4))
for tid in track_ids:
    r = results[tid]
    ax4.plot(r["t_mid"], r["speed"], color=colors[tid], lw=1.3, label=f"Track {tid}")

ax4.set_xlabel("Time (s)")
ax4.set_ylabel("Speed (pixel/sec)")
ax4.set_title("All Tracks — Speed Comparison")
ax4.legend(fontsize=8, ncol=4)
ax4.grid(True, alpha=0.3)
fig4.tight_layout()

if args.save:
    base, ext = os.path.splitext(args.save)
    ext = ext or ".png"
    if args.fig2only:
        save_dir  = os.path.dirname(args.save)
        name_only = os.path.basename(base)
        dir_cumul = os.path.join(save_dir, "cumulative")
        dir_frame = os.path.join(save_dir, "framewise")
        os.makedirs(dir_cumul, exist_ok=True)
        os.makedirs(dir_frame, exist_ok=True)

        p_c = os.path.join(dir_cumul, f"{name_only}{ext}")
        p_f = os.path.join(dir_frame, f"{name_only}{ext}")
        fig2a.savefig(p_c, dpi=150, bbox_inches="tight")
        fig2b.savefig(p_f, dpi=150, bbox_inches="tight")
        print(f"saved (cumulative): {p_c}")
        print(f"saved (per-frame): {p_f}")
        plt.close("all")
    else:
        for idx, fig in enumerate([fig1, fig2, fig3, fig4], start=1):
            path = f"{base}_fig{idx}{ext}"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(f"saved: {path}")
else:
    plt.show()
