import numpy as np
import os
import h5py, hdf5plugin
from util.data import read_txt_results
from pathlib import Path
from scipy.interpolate import interp1d

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from script.vis.vis_evaluate_result import make_video
import cv2
from representations import process_seq_dir, process_seq_dir_async,  TimeSurface
from concurrent.futures import ThreadPoolExecutor, as_completed


def _ms_to_idx(ts_us, duration_ms):
    # us -> ms
    # import ipdb; ipdb.set_trace()
    ts_ms = ts_us / 1e3
    # max_t = np.ceil(ts_ms[-1]).astype(np.int64)
    # l = np.searchsorted(ts_ms, list(range(0, max_t)))
    l = np.searchsorted(ts_ms, list(range(0, duration_ms+1)))
    return l

def events_transform(root_dir, sequence_name,  factors, offsets, n_interval =100, transform_p=""):
    sequence_dir = Path(os.path.join(root_dir,sequence_name))
    frame_ts_arr = np.genfromtxt(str(sequence_dir / "images.txt"))
    frame_ts_output_path = str(sequence_dir / f"images{transform_p}.txt")
    assert transform_p != ""
    gt_dir = Path(f'{CODE_ROOT}/datasets/gt_tracks')

    track_data_gt = read_txt_results(
        str(gt_dir / f"{sequence_name}.gt.txt")
    )
    event_prefix = "events_syn"
    output_event_prefix =f"events{transform_p}"

    dir_representation = os.path.join(root_dir,
                sequence_name,
                event_prefix)
    event_path = os.path.join(dir_representation ,"events.h5")
    event_output_path = event_path.replace(event_prefix, output_event_prefix)
    os.makedirs(os.path.split(event_output_path)[0], exist_ok=True)
    f = h5py.File(event_path,"r")
    t = f["t"][:]
    t_f = warp_t_by_intervals(t, num_intervals=n_interval, factors=factors, offsets = offsets, t_min= t.min(), t_max=t.max())

    ms_to_idx = _ms_to_idx(ts_us=t_f, duration_ms=int(t_f[-1]*1e-3))

    hf = h5py.File(f'{event_output_path}', 'w')
    hf.create_dataset('t', data=t_f.astype('i8'), compression="gzip", compression_opts=9)
    hf.create_dataset('y', data=f["y"][:].astype('u2'), compression="gzip", compression_opts=9)
    hf.create_dataset('x', data=f["x"][:].astype('u2'), compression="gzip", compression_opts=9)
    hf.create_dataset('p', data=f["p"][:].astype('u1'), compression="gzip", compression_opts=9)
    # hf.create_dataset('t_offset', data=np.array(0).astype('i8'), compression="gzip", compression_opts=9)
    hf.create_dataset('ms_to_idx', data=ms_to_idx.astype('u8'), compression="gzip", compression_opts=9)
    hf.close()
    track_data_gt[:,1] = warp_t_by_intervals(track_data_gt[:,1]*1e6, num_intervals=n_interval, factors=factors,offsets=offsets, t_min=t.min(), t_max = t.max()) * 1e-6
    np.savetxt(
        str(gt_dir / f"{sequence_name}{transform_p}.gt.txt"),
        track_data_gt,
        fmt=["%d", "%.9f", "%d", "%d"],
        delimiter=" "
    )
    frame_ts_arr_output = warp_t_by_intervals(frame_ts_arr*1e6, num_intervals=n_interval, factors=factors, offsets=offsets, t_min=t.min(), t_max = t.max()) * 1e-6
    np.savetxt(
        frame_ts_output_path,
        frame_ts_arr_output,
        fmt="%.9f"
    )

def make_factors(time_tuple, n_interval):
    edges = np.linspace(0.0, 1.0, n_interval + 1)

    edges_start = edges[:-1]
    factors = np.ones(n_interval)*0.2
    offsets = np.zeros(n_interval)
    for t, times, offset in time_tuple:
        idx = np.searchsorted(edges_start, t, side="left")-1
        factors[idx] *= times
        offsets[idx] += offset
    
    return factors, offsets



def warp_t_by_intervals(timestamp, num_intervals, factors, offsets, t_min, t_max):
    """
    events: np.ndarray, shape (N, 4) = [t, x, y, p]  (t assumed monotonically increasing)
    num_intervals: number of intervals to split into (default 10)
    factors:
        - None: factor=1.0 for every interval (no warp)
        - a single float: the same factor for every interval
        - list/np.array of length num_intervals: a different factor per interval
          e.g. [0.25, 0.25, 4.0, 1.0, ...]
    start_time: start time of the new event stream (default 0.0)

    return:
        warped_events: same shape as events, with only t warped
    """

    t = timestamp

    total_dur = t_max - t_min

    # [t_min, t_min+Δ, ..., t_max]
    edges = t_min + np.linspace(0.0, total_dur, num_intervals + 1)


    #mapping rule = (t-a)*factor + a 
    a = edges[:-1]
    b = edges[1:]
    interval_f = (b-a)*(factors + offsets)
    edges_f = np.cumsum(np.concatenate([edges[0:1], interval_f]))
    c = edges_f[:-1]
    d = edges_f[1:]

    idx = np.clip(np.searchsorted(a, t, side="right")-1, 0, num_intervals-1)
    t_p = (t-a[idx])*factors[idx]+c[idx] + (b[idx]-a[idx])*offsets[idx]

    return t_p


if __name__ == "__main__":
    root_dir = f"{CODE_ROOT}/datasets/ec_subseq"
    sequence_names =["shapes_translation_8_88",
            "shapes_rotation_165_245",
            "shapes_6dof_485_565",
            "boxes_translation_330_410",
            "boxes_rotation_198_278",]
    #factors_list = [(0.10, 1.0, 0)] # _timeplayed_faster_wo_stop
    factors_list = [(0.10, 1.0, 5)] #_timeplayed_faster
    n_interval = 100
    ts = TimeSurface((180,240,10))
    dt = 10
    factors, offsets= make_factors(factors_list, n_interval)
    transform_p = "_timeplayed_faster"
    for sequence_name in sequence_names:
        #events_transform(root_dir, sequence_name=sequence_name, n_interval=n_interval, factors=factors, offsets= offsets, transform_p=transform_p)
        process_seq_dir_async(os.path.join(root_dir, sequence_name), ts, dt, event_prefix=f"events{transform_p}")