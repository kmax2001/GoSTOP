import os

import cv2
import numpy as np
import random
from collections import Counter
from matplotlib import pyplot as plt
import matplotlib.cm as cm
import h5py, hdf5plugin
#import torch_geometric
import tqdm
from typing import List, Tuple, Union
#from torch_geometric.transforms import FixedPoints




def generate_track_colors_y(points):
    # points: (N, 2) array of x, y coordinates
    y = points[:, 1]
    # Normalize y to [0, 1] for colormap mapping
    import pdb; pdb.set_trace()
    y_norm = (y - np.min(y)) / (np.ptp(y) + 1e-8)
    colormap = cm.get_cmap('rainbow')
    colors = [tuple(colormap(val)[:3]) for val in y_norm]
    return colors


def generate_track_colors_by_index(points_or_n, ids=None, colormap_name='tab20'):
    """
    Generate a list of distinct colors by index.

    Mapping rule:
    - Determine N (number of tracks) from `points_or_n`: if it's an array with shape (N,2)
      use N, otherwise if it's an integer treat it as N.
    - Sample the matplotlib colormap `colormap_name` evenly across [0,1]: value = i/(N-1)
      (if N==1 value=0.5).
    - Return a list of (r,g,b) floats in [0,1] matching matplotlib format.
    - If `ids` is provided (list-like with length N) the function returns a dict mapping
      id -> color; otherwise it returns an ordered list of colors (index -> color).

    This format is compatible with `render_pred_tracks` which accepts (r,g,b) tuples.
    """
    import numpy as _np
    from matplotlib import cm as _cm

    # determine number of tracks
    if hasattr(points_or_n, "ndim"):
        try:
            N = int(points_or_n.shape[0])
        except Exception:
            N = int(points_or_n)
    else:
        N = int(points_or_n)

    cmap = _cm.get_cmap(colormap_name)
    if N <= 1:
        vals = [0.5]
    else:
        vals = [_i / (N - 1) for _i in range(N)]

    colors = [tuple(cmap(v)[:3]) for v in vals]

    if ids is None:
        return colors
    # map provided ids to colors in order
    color_map = {}
    for idx, _id in enumerate(ids):
        color_map[_id] = colors[idx % len(colors)]
    return color_map


def generate_track_colors(n_tracks):
    track_colors = []
    for i_track in range(n_tracks):
        track_colors.append(
            (
                random.randint(0, 255) / 255.0,
                random.randint(0, 255) / 255.0,
                random.randint(0, 255) / 255.0,
            )
        )
    return track_colors


def render_pred_tracks(pred_track_interpolator, t, img, track_colors, dt_track=0.0025):
    # Create figure
    fig = plt.figure()
    ax = fig.add_subplot()
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    # ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.autoscale(False)

    for track_id in range(pred_track_interpolator.n_corners):
        pred_track_data_curr = pred_track_interpolator.interpolate(track_id, t)

        if not isinstance(pred_track_data_curr, type(None)):
            pred_track_data_hist = pred_track_interpolator.history(
                track_id, t, dt_track
            )

            # ToDo: Change back
            pred_track_data_hist = np.concatenate(
                [pred_track_data_hist, pred_track_data_curr[None, :]], axis=0
            )

            ax.plot(
                pred_track_data_hist[:, 0],
                pred_track_data_hist[:, 1],
                color=track_colors[track_id],
                alpha=0.5,
                linewidth=8,
                linestyle="solid",
            )

    for track_id in range(pred_track_interpolator.n_corners):
        pred_track_data_curr = pred_track_interpolator.interpolate(track_id, t)

        if not isinstance(pred_track_data_curr, type(None)):

            ax.scatter(
                pred_track_data_curr[0],
                pred_track_data_curr[1],
                color=track_colors[track_id],
                alpha=1,
                linewidth=6,
                s=40,
                marker="o",
            )

    ax.axis("off")
    fig.subplots_adjust(bottom=0, top=1, left=0, right=1)
    fig_array = fig_to_img(fig)
    plt.close(fig)
    return fig_array



def fig_to_img(fig):
    fig.canvas.draw()
    #data = np.fromstring(fig.canvas.tostring_rgb(), dtype=np.uint8, sep="")
    rgba_buffer = fig.canvas.buffer_rgba()
    data = np.frombuffer(rgba_buffer, dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    return data.reshape((h, w, 4))[:,:,:3]


def event_voxel_to_rgb(event_voxel):
    H, W = event_voxel.shape[-2:]
    img = np.full((H,W,3), fill_value=255,dtype='uint8')

    event_image = np.sum(event_voxel, axis=0)

    # assume the most frequent value corresponds to no event
    a_list = event_image.ravel().tolist()
    counts = Counter(a_list)
    most_frequent = counts.most_common(1)
    most_frequent_element = most_frequent[0][0]
    event_image = event_image - most_frequent_element

    # assume the mean value corresponds to no event
    # event_image = event_image - np.mean(event_image)

    max_v = np.max(np.abs(event_image))
    event_image = event_image / max_v

    magnitude = np.abs(event_image) ** 0.5
    base = 0.2
    color_mag = ((1-base) * 255 * magnitude).astype(np.uint8)
    color_full = np.ones_like(color_mag) * 255
    img[event_image > 0] = np.stack([color_full, 255-color_mag, 255-color_mag], axis=-1)[event_image > 0]
    img[event_image < 0] = np.stack([1-color_mag, 255-color_mag, color_full], axis=-1)[event_image < 0]

    return img


def time_surface_to_rgb(event_voxel):
    C, H, W = event_voxel.shape[-3:]
    img = np.full((H,W,3), fill_value=255,dtype='uint8')

    event_voxel[:C//2] = -event_voxel[:C//2]
    event_image = np.sum(event_voxel, axis=0)

    # assume the most frequent value corresponds to no event
    a_list = event_image.ravel().tolist()
    counts = Counter(a_list)
    most_frequent = counts.most_common(1)
    most_frequent_element = most_frequent[0][0]
    event_image = event_image - most_frequent_element

    # assume the mean value corresponds to no event
    # event_image = event_image - np.mean(event_image)

    max_v = np.max(np.abs(event_image))
    event_image = event_image / max_v

    magnitude = np.abs(event_image) ** 0.25
    base = 0.2
    color_mag = ((1-base) * 255 * magnitude).astype(np.uint8)
    color_full = np.ones_like(color_mag) * 255
    img[event_image > 0] = np.stack([color_full, 255-color_mag, 255-color_mag], axis=-1)[event_image > 0]
    img[event_image < 0] = np.stack([255-color_mag, 255-color_mag, color_full], axis=-1)[event_image < 0]

    return img


# generate random color for each instance
def generate_random_color(ids):
    num = len(ids)
    colors = np.random.randint(0, 255, (num, 3))
    color_map = {}
    for index, _id in enumerate(ids):
        color_map[_id] = colors[index]

    return color_map


def instance_image_to_rgb(instance_image, color_map=None):
    object_ids = np.unique(instance_image)
    if color_map is None:
        color_map = generate_random_color(object_ids.tolist())
    seg_vis = np.zeros(list(instance_image.shape) + [3], dtype=np.uint8)
    for s in object_ids:
        seg_vis[instance_image == s] = color_map[s]
    return seg_vis

def get_patch_graph(event, u_center, patch_size, start_ind, end_ind, sample_n=None):

    p = (2*event['p'][start_ind:end_ind]-1)
    t = event['t'][start_ind:end_ind]*1e-6 #ms to s
    x = event['x'][start_ind:end_ind]
    y = event['y'][start_ind:end_ind]
    center = np.rint(u_center).astype(np.uint16).reshape((2,))
    x_min = center[0]-patch_size//2
    x_max = center[0]+patch_size//2
    y_min = center[1]-patch_size//2
    y_max = center[1]+patch_size//2
    mask = (x>=x_min) & (x<x_max) & (y>=y_min) & (y<y_max)
    x, y, t, p = x[mask], y[mask], t[mask], p[mask]
    x -= x_min.astype(np.uint16)
    y -= y_min.astype(np.uint16)
    x, pos = torch.from_numpy(p).unsqueeze(1).float(), torch.from_numpy(np.stack([x,y,t], axis = 1)).float()
    assert not ((pos[:,0]>=patch_size).any() or (pos[:,1]>=patch_size).any())
    data = Data(x=x.type(torch.float32), pos=pos)
    events_n = data.x.shape[0]
    if sample_n is not None and events_n> sample_n :
        #data.x = data.x[:sample_n]
        #data.pos = data.pos[:sample_n]
        sampler = FixedPoints(num=sample_n, allow_duplicates=False, replace=False)
        data = sampler(data)
    if len(x)==0:
        print("zero node detected")
        return Data(x=torch.zeros((1,1)), pos=torch.zeros(1,3), edge_index=torch.zeros((2,1), dtype=torch.long))
    return data

def graph(data, ax: plt.Axes = None) -> plt.Axes:
    """Plot graph nodes and edges by drawing the nodes as points and connecting them by lines as defined
    in the `edge_index` attribute. Note: This function is quite slow, since the axes plot is called individually
    for each edge.

    :param data: sample graph object (pos, edge_index).
    :param ax: matplotlib axes to draw in.
    """
    if not ax:
        fig, ax = plt.subplots(1, 1)

    pos_x = data.pos[:, 0]
    pos_y = data.pos[:, 1]
    t = data.pos[:,2]
    t_min, t_max = t.min(), t.max()
    t_norm = (t - t_min) / (t_max - t_min + 1e-8)

    if (edge_index := getattr(data, "edge_index")) is not None:
        for edge in tqdm.tqdm(edge_index.T):
            pos_edge = data.pos[[edge[0], edge[1]], :]
            ax.plot(pos_edge[:, 0], pos_edge[:, 1], "k-", linewidth=0.1)
            
    ax.scatter(pos_x, pos_y, c=t_norm, cmap = "plasma",  s=2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig("test_graph_32.png", bbox_inches= "tight", pad_inches=0)
    plt.close(fig)
    
    
def paste_patch_clipped(
    canvas: np.ndarray, patch: np.ndarray, info: dict, **kwargs
):
    H, W, C = canvas.shape
    assert C == 3, "canvas must be RGB (H, W, 3)"
    assert patch.ndim == 3 and patch.shape[2] == 3, "patch must be RGB"
    u_center = info["current_center"]
    u_center_gt = info["current_center_gt"]
    patch_size = info["patch_size"]
    stacked = info["stacked_length"]
    action = info["action"]
    scene_name = info.get("scene_name", "unknown_scene")

    r = patch_size // 2  # 61 -> 30

    if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
        ph, pw = patch.shape[:2]
        if ph < patch_size or pw < patch_size:
            raise ValueError(f"patch is smaller than patch_size: patch={patch.shape}, patch_size={patch_size}")
        y0 = (ph - patch_size) // 2
        x0 = (pw - patch_size) // 2
        patch = patch[y0:y0+patch_size, x0:x0+patch_size, :]
    u, v = u_center.astype(int)
    u1, v1 = u_center_gt.astype(int)
    x1 = u - r
    y1 = v - r
    x2 = u + r 
    y2 = v + r 

    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(W, x2)
    cy2 = min(H, y2)
    if cx1 >= cx2 or cy1 >= cy2:
        return canvas

    px1 = cx1 - x1
    py1 = cy1 - y1
    px2 = px1 + (cx2 - cx1)
    py2 = py1 + (cy2 - cy1)

    canvas[cy1:cy2, cx1:cx2, :] = patch[py1:py2, px1:px2, :]
    cv2.rectangle(canvas, tuple((u_center_gt-r).astype(int)), tuple((u_center_gt+r).astype(int)), (0, 255, 0), thickness=1)
    cv2.rectangle(canvas, tuple((u_center-r).astype(int)), tuple((u_center+r).astype(int)), (0, 0, 0), thickness=1)
    cv2.putText(canvas, f"stacked: {stacked}_" + ("stop" if action == 1 else "go")+f" /r:{info['reward']:.1f}", (u1 - r, v1 - r - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    text_pos = (15, 30)
    cv2.putText(canvas, f"Scene: {scene_name}", text_pos, 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(canvas, f"Scene: {scene_name}", text_pos, 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    # if scene_name == "37_143" and (info["left_norm"]) < 0.3:
    #     import pdb; pdb.set_trace()

    if "vis" in info and "y" in info:
        vis_val = int(info["vis"])
        left_val = float(info["left_norm"])
        y_err = info["y"].flatten()
        mov = info["gt_movement"].flatten()
        
        # priv_text = f"V:{vis_val} L:{left_val:.2f} E:[{y_err[0]:.1f},{y_err[1]:.1f}] M:[{mov[0]:.1f},{mov[1]:.1f}] x^:{u:.1f},{v:.1f} x:{u1:.1f},{v1:.1f}"
        priv_text = f"V:{vis_val} E:[{y_err[0]:.1f},{y_err[1]:.1f}] x^:{u:.1f},{v:.1f} x:{u1:.1f},{v1:.1f}"
        
        cv2.putText(canvas, priv_text, (u1 - r, v1 - r - 22), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1)
    if "probs" in kwargs:
        probs = kwargs["probs"]
        prob_text = f"P(stop): {probs[1]:.2f}, P(go): {probs[0]:.2f}"
        cv2.putText(canvas, prob_text, (u1 - r, v1 + r + 15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1)
    if "s_vis" in kwargs:
        s_vis = kwargs["s_vis"]
        h, w = s_vis.shape[:2]
        canvas[-h:,:w] = s_vis
    canvas[-patch_size:, -patch_size:, :] = info["ref_xx"].transpose(1,2,0) * 255.0

    return canvas

if __name__ =="__main__":
    from glob import glob
    import os
    import pdb
    from representations import * 
    # t_init = 15208592
    # t_end  = 15218592
    # event_path = f"{_ROOT}/datasets/MultiTrack/train/20240410-125048_1/events/events.h5"
    # time_start = 100
    # time_end = 110
    # with h5py.File(event_path, "r") as f:
    #     start_ind = f['ms_to_idx'][time_start]
    #     end_ind = f['ms_to_idx'][time_end]
    #     data = get_patch_graph(f, np.array([100,100]), 62, start_ind, end_ind, 2500)
    #     data.edge_index = radius_graph(data.pos, r=5, max_num_neighbors=32)

    #     ax_res = graph(data)
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    #event_ts_path = f"{_ROOT}/datasets/ec_subseq/shapes_translation_8_88/events_syn/events.h5"
    event_ts_path = f"{_ROOT}/datasets/ec_subseq/shapes_6dof_485_565/events_syn/events.h5"
    
    # ts_path = f"{_ROOT}/datasets/MultiTrack/train/20240410-125048_3/events/0.0200/time_surfaces_v2_5/0000000.h5"
    # with h5py.File(ts_path, "r") as f:
    #     ts = f["time_surface"][:]
    #     img = time_surface_to_rgb(ts.transpose(2,0,1))
    #     cv2.imwrite("test.png", img)

    with h5py.File(event_ts_path, "r") as f:
        t = f["t"][:]
        x = f["x"][:]
        y = f["y"][:]
        p = f["p"][:]
        t_init= t[0]
        t_end = t[0]+50*1000       #menu 10, 50
        idx0 = np.searchsorted(t, t_init, side='left')
        idx1 = np.searchsorted(t, t_end, side='left')
        t = t[idx0:idx1]
        x = x[idx0:idx1]
        y = y[idx0:idx1]
        p = p[idx0:idx1]
        t = (t - t[0]).astype('float32')
        t = (t/t[-1])
        x = x.astype('float32')
        y = y.astype('float32')
        pol = p.astype('float32')
        event_data_torch = {
            'p': torch.from_numpy(pol),
            't': torch.from_numpy(t),
            'x': torch.from_numpy(x),
            'y': torch.from_numpy(y),
        }
        ts = TimeSurface((180,240,10))
        ts = ts.convert(event_data_torch)
        img = time_surface_to_rgb(ts.permute(2,0,1).numpy())
        cv2.imwrite("test.png", img)
    