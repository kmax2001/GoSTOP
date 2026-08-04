import numpy as np
import os
import h5py
import matplotlib.pyplot as plt


def _slice_h5_events(f, duration_s=None):
    if duration_s is None:
        return (
            np.array(f["x"][:]),
            np.array(f["y"][:]),
            np.array(f["t"][:]),
            np.array(f["p"][:]),
        )

    start_s, end_s = duration_s
    start_ms = max(0, int(start_s * 1000))
    end_ms = max(start_ms, int(end_s * 1000))

    ms_to_idx = f["ms_to_idx"][:]
    max_ms = len(ms_to_idx) - 1
    start_ms = min(start_ms, max_ms)
    end_ms = min(end_ms, max_ms)
    start_idx = int(ms_to_idx[start_ms])
    end_idx = int(ms_to_idx[end_ms])
    return (
        np.array(f["x"][start_idx:end_idx]),
        np.array(f["y"][start_idx:end_idx]),
        np.array(f["t"][start_idx:end_idx]),
        np.array(f["p"][start_idx:end_idx]),
    )


def events_xypt_to_gray_image(
    x,
    y,
    p,
    t=None,
    height=None,
    width=None,
    gain=20.0,
    base_value=128,
    temporal_fade=False,
    temporal_fade_min=0.2,
    temporal_fade_gamma=1.0,
):
    if len(x) == 0:
        if height is None or width is None:
            raise ValueError("No events in the requested duration. Provide height and width to create an empty image.")
        return np.full((height, width), base_value, dtype=np.uint8)

    x = x.astype(int)
    y = y.astype(int)
    p_signed = np.where(p > 0, 1.0, -1.0)
    event_weights = np.ones_like(p_signed, dtype=np.float32)

    if temporal_fade and t is not None and len(t) > 1:
        t = t.astype(np.float64)
        t0 = float(np.min(t))
        t1 = float(np.max(t))
        denom = max(t1 - t0, 1e-12)
        # Older events -> smaller weight, recent events -> larger weight.
        time_norm = np.clip((t - t0) / denom, 0.0, 1.0)
        event_weights = temporal_fade_min + (1.0 - temporal_fade_min) * np.power(time_norm, temporal_fade_gamma)
        event_weights = event_weights.astype(np.float32)

    if width is None:
        width = int(np.max(x) + 1)
    if height is None:
        height = int(np.max(y) + 1)

    img_accum = np.full((height * width,), float(base_value), dtype=np.float32)
    flat_indices = y * width + x
    valid_mask = (
        (x >= 0) & (x < width) &
        (y >= 0) & (y < height) &
        (flat_indices >= 0) & (flat_indices < height * width)
    )
    if np.any(valid_mask):
        np.add.at(
            img_accum,
            flat_indices[valid_mask],
            p_signed[valid_mask] * event_weights[valid_mask] * gain,
        )

    img = img_accum.reshape((height, width))
    return np.clip(img, 0, 255).astype(np.uint8)


def event_path_duration_to_gray_image(
    event_path,
    duration_s=None,
    height=None,
    width=None,
    gain=20.0,
    base_value=128,
    temporal_fade=False,
    temporal_fade_min=0.2,
    temporal_fade_gamma=1.0,
):
    if event_path.endswith(".h5"):
        with h5py.File(event_path, "r") as f:
            x, y, t, p = _slice_h5_events(f, duration_s=duration_s)
    elif event_path.endswith(".npy"):
        events = np.load(event_path)
        if duration_s is None:
            selected = events
        else:
            t = events[:, 2]
            start_us = duration_s[0] * 1e6
            end_us = duration_s[1] * 1e6
            selected = events[(t >= start_us) & (t < end_us)]
        x = selected[:, 0] if len(selected) > 0 else np.array([], dtype=np.int32)
        y = selected[:, 1] if len(selected) > 0 else np.array([], dtype=np.int32)
        t = selected[:, 2] if len(selected) > 0 else np.array([], dtype=np.float64)
        p = selected[:, 3] if len(selected) > 0 else np.array([], dtype=np.int8)
    else:
        raise ValueError(f"Unsupported event file format: {event_path}")

    return events_xypt_to_gray_image(
        x=x,
        y=y,
        p=p,
        t=t,
        height=height,
        width=width,
        gain=gain,
        base_value=base_value,
        temporal_fade=temporal_fade,
        temporal_fade_min=temporal_fade_min,
        temporal_fade_gamma=temporal_fade_gamma,
    )


def h5_to_npy(h5_path, out_npy=None, duration = None): #duration in seconds
    if out_npy is None:
        out_npy = os.path.splitext(h5_path)[0] + ".npy"
    with h5py.File(h5_path, "r") as f:
        # Expect datasets named 'x','y','t','p'
        if duration is not None:
            start_ind = f["ms_to_idx"][int(duration[0])]
            end_ind = f["ms_to_idx"][int(duration[1])]
        else:
            start_ind = 0
            end_ind = None
        x = np.array(f["x"][start_ind:end_ind])
        y = np.array(f["y"][start_ind:end_ind])
        t = np.array(f["t"][start_ind:end_ind])
        p = np.array(f["p"][start_ind:end_ind])
        events = np.stack([x, y, t, p], axis=1)
        np.save(out_npy, events)
    return out_npy

def generate_frames(file_path, dt_us=50000):
    print(f"Loading {file_path}...")
    events = np.load(file_path)
    
    # 0:x, 1:y, 2:t, 3:p
    x = events[:, 0].astype(int)
    y = events[:, 1].astype(int)
    t = events[:, 2]
    p = events[:, 3]
    
    print(f"Loaded {len(t)} events.")
    
    # Normalize polarity to {-1, 1}
    unique_p = np.unique(p)
    if set(unique_p.tolist()) <= {0, 1}:
        p_signed = np.where(p > 0, 1, -1)
    else:
        p_signed = np.where(p > 0, 1, -1)
        
    width = int(x.max() + 1)
    height = int(y.max() + 1)
    
    print(f"Resolution: {width} x {height}")
    
    t_min = t.min()
    t_max = t.max()
    duration = t_max - t_min
    
    num_frames = int(duration / dt_us)
    print(f"Generation approx {num_frames} frames with interval {dt_us} us.")
    
    # Create output directory
    # Save in a folder named 'gray_frames_33ms' inside the data folder
    out_dir = os.path.join(os.path.dirname(file_path), "gray_frames_33ms")
    os.makedirs(out_dir, exist_ok=True)
    
    # Iterate
    current_t = t_min
    frame_idx = 0
    
    # Pre-calculate bin indices to speed up loop (optional, but sorting/searching is needed)
    # Since events are sorted by time usually, we can iterate indices.
    
    # Check if sorted
    if not np.all(np.diff(t) >= 0):
        print("Events not sorted by time. Sorting...")
        sort_idx = np.argsort(t)
        x = x[sort_idx]
        y = y[sort_idx]
        t = t[sort_idx]
        p_signed = p_signed[sort_idx]
    
    start_idx = 0
    max_idx = len(t)
    
    while current_t < t_max:
        end_t = current_t + dt_us
        
        # Find end index efficiently
        # Since we are iterating sequentially, we can search from start_idx
        idx = start_idx
        # Simple loop search is slow in python. Using np.searchsorted is better.
        # But doing searchsorted on the whole array every time is inefficient if array is huge.
        # However, searchsorted is O(log N), so it's fine.
        
        # Search range could be restricted but global searchsorted is fast enough for 8M points.
        end_idx = np.searchsorted(t, end_t, side='left')
        
        if end_idx == start_idx:
            # No events in this interval
            # Just save empty gray frame
            img = np.full((height, width), 128, dtype=np.uint8)
        else:
            x_chunk = x[start_idx:end_idx]
            y_chunk = y[start_idx:end_idx]
            p_chunk = p_signed[start_idx:end_idx]
            img = events_xypt_to_gray_image(
                x_chunk, y_chunk, p_chunk, height=height, width=width, gain=20.0, base_value=128
            )
            
        save_path = os.path.join(out_dir, f"frame_{frame_idx:05d}.png")
        plt.imsave(save_path, img, cmap='gray', vmin=0, vmax=255)
        
        if frame_idx % 50 == 0:
            print(f"Saved frame {frame_idx}: {save_path} (Events: {end_idx - start_idx})")
        
        start_idx = end_idx
        current_t = end_t
        frame_idx += 1

    print(f"Done. Saved {frame_idx} frames to {out_dir}")

if __name__ == "__main__":
    # Example path - change to your file. Supports .npy or .h5
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = f"{_ROOT}/datasets/real/2026_01_21_02_57_02/events_syn/events.h5"
    # path = f"{_ROOT}/datasets/real/2026_01_21_02_47_20/events_syn/events.h5"
    # If input is an HDF5 `events.h5` with datasets `x`,`y`,`t`,`p`, convert to .npy then run


    if path.endswith('.h5'):
        npy_path = h5_to_npy(path)
        generate_frames(npy_path)
    else:
        generate_frames(path)
