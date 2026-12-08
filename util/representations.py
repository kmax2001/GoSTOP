import torch
import numpy as np
from enum import Enum, auto

import hdf5plugin
import h5py
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import pdb
import time 
#from torch_geometric.data import Data
#from torch_geometric.nn.pool import radius_graph
#from torch_geometric.transforms import FixedPoints
import time

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


@njit(cache=True, nogil=True)
def _speed_invariant_time_surface_kernel(x, y, p, t, H, W, C, radius, normalize):
    out = np.zeros((C, H, W), dtype=np.float32)
    n_bins = C // 2
    max_rank = np.float32((2 * radius + 1) * (2 * radius + 1))

    for idx in range(x.shape[0]):
        xi = int(x[idx])
        yi = int(y[idx])
        pi = int(p[idx])

        if xi < 0 or xi >= W or yi < 0 or yi >= H or pi < 0 or pi > 1:
            continue

        bi = int(np.floor(t[idx] * n_bins - 1e-12))
        if bi < 0:
            bi = 0
        elif bi >= n_bins:
            bi = n_bins - 1

        c = 2 * bi + pi
        x0 = max(0, xi - radius)
        x1 = min(W, xi + radius + 1)
        y0 = max(0, yi - radius)
        y1 = min(H, yi + radius + 1)
        center_value = out[c, yi, xi]

        for yy in range(y0, y1):
            for xx in range(x0, x1):
                if out[c, yy, xx] > center_value:
                    out[c, yy, xx] -= np.float32(1.0)

        out[c, yi, xi] = max_rank

    if normalize:
        out /= max_rank

    return np.transpose(out, (1, 2, 0))

class EventRepresentationTypes(Enum):
    time_surface = 0
    voxel_grid = 1
    event_stack = 2
    event_graph = 3
    speed_invariant_time_surface = 4


class EventRepresentation:
    def __init__(self):
        pass

    def convert(self, events):
        raise NotImplementedError


class TimeSurface(EventRepresentation):
    def __init__(self, input_size: tuple):
        assert len(input_size) == 3
        self.input_size = input_size
        self.time_surface = torch.zeros(input_size, dtype=torch.float, requires_grad=False)
        self.n_bins = input_size[2] // 2

    @torch.no_grad()
    def convert(self, events):
        H, W, C = self.input_size
        device = events['p'].device

        out = torch.zeros((C, H, W), dtype=torch.float, device=device)

        x = events['x'].to(device).long()
        y = events['y'].to(device).long()
        p = events['p'].to(device).long()
        t = events['t'].to(device).float()

        eps = 1e-12
        bin_idx = torch.clamp((t * self.n_bins - eps).floor().long(), min=0, max=self.n_bins - 1)
        #bin_idx : 0 0 0 0 0 1 1 1 1 ... 4 4 4 4 
        valid = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (p >= 0) & (p <= 1)
        if valid.any():
            x = x[valid]; y = y[valid]; p = p[valid]; t = t[valid]; bin_idx = bin_idx[valid]

            c = (2 * bin_idx + p).long()  # [N_valid]

            # index = c*H*W + y*W + x
            flat_idx = (c * (H * W) + y * W + x).long()

            out_flat = out.view(-1)
            out_flat.scatter_reduce_(0, flat_idx, t, reduce='amax')  # PyTorch 2.0+

        return out.permute((1,2,0))  # (C, H, W) -> (H, W, C)


class SpeedInvariantTimeSurface(EventRepresentation):
    def __init__(self, input_size: tuple, radius: int = 2, normalize: bool = True):
        assert len(input_size) == 3
        assert input_size[2] % 2 == 0
        self.input_size = input_size
        self.radius = int(radius)
        self.normalize = normalize
        self.max_rank = float((2 * self.radius + 1) ** 2)
        self.n_bins = input_size[2] // 2
        self.time_surface = torch.zeros(input_size, dtype=torch.float, requires_grad=False)

    @torch.no_grad()
    def convert(self, events):
        H, W, C = self.input_size
        device = events['p'].device

        x = events['x'].detach().cpu().numpy().astype(np.int64, copy=False)
        y = events['y'].detach().cpu().numpy().astype(np.int64, copy=False)
        p = events['p'].detach().cpu().numpy().astype(np.int64, copy=False)
        t = events['t'].detach().cpu().numpy().astype(np.float32, copy=False)

        if t.shape[0] > 1 and np.any(t[:-1] > t[1:]):
            order = np.argsort(t)
            x = x[order]
            y = y[order]
            p = p[order]
            t = t[order]

        out = _speed_invariant_time_surface_kernel(
            x, y, p, t, H, W, C, self.radius, self.normalize
        )
        return torch.from_numpy(np.ascontiguousarray(out)).to(device=device)


class VoxelGrid(EventRepresentation):
    def __init__(self, input_size: tuple, normalize: bool):
        assert len(input_size) == 3
        self.voxel_grid = torch.zeros((input_size), dtype=torch.float, requires_grad=False)
        self.input_size = input_size
        self.nb_channels = input_size[2]
        self.normalize = normalize

    def convert(self, events):
        H, W, C = self.voxel_grid.shape
        with torch.no_grad():
            self.voxel_grid = torch.zeros((self.input_size), dtype=torch.float, requires_grad=False,
                                          device=events['p'].device)
        
            voxel_grid = self.voxel_grid.clone()
            voxel_grid = voxel_grid.permute((2,0,1))

            t_norm = events['t']
            t_norm = (C - 1) * (t_norm-t_norm[0]) / (t_norm[-1]-t_norm[0])

            x0 = events['x'].int()
            y0 = events['y'].int()
            t0 = t_norm.int()

            value = 2*events['p']-1

            for xlim in [x0,x0+1]:
                for ylim in [y0,y0+1]:
                    for tlim in [t0,t0+1]:

                        mask = (xlim < W) & (xlim >= 0) & (ylim < H) & (ylim >= 0) & (tlim >= 0) & (tlim < self.nb_channels)
                        interp_weights = value * (1 - (xlim-events['x']).abs()) * (1 - (ylim-events['y']).abs()) * (1 - (tlim - t_norm).abs())

                        index = H * W * tlim.long() + \
                                W * ylim.long() + \
                                xlim.long()

                        voxel_grid.put_(index[mask], interp_weights[mask], accumulate=True)

            if self.normalize:
                mask = torch.nonzero(voxel_grid, as_tuple=True)
                if mask[0].size()[0] > 0:
                    mean = voxel_grid[mask].mean()
                    std = voxel_grid[mask].std()
                    if std > 0:
                        voxel_grid[mask] = (voxel_grid[mask] - mean) / std
                    else:
                        voxel_grid[mask] = voxel_grid[mask] - mean
        voxel_grid = voxel_grid.permute((1,2,0))
        return voxel_grid


class EventStack(EventRepresentation):
    def __init__(self, input_size: tuple):
        assert len(input_size) == 3
        self.input_size = input_size  # (H, W, C)
        self.nb_channels = input_size[2]
        self.event_stack = torch.zeros(input_size, dtype=torch.float)

    @torch.no_grad()
    def convert(self, events):
        H, W, C = self.input_size
        device = events["p"].device

        # (N,)
        x = events["x"].long()
        y = events["y"].long()
        p = (2 * events["p"].long() - 1).float()  # {0,1} -> {-1,+1}
        t = events["t"].float()

        if t.numel() > 1:
            if not torch.all(t[:-1] <= t[1:]):
                idx = torch.argsort(t)
                t, x, y, p = t[idx], x[idx], y[idx], p[idx]

        t_min = t.min()
        t_max = t.max()
        denom = (t_max - t_min).clamp_min(1e-12)
        t01 = (t - t_min) / denom

        bin_idx = torch.clamp((t01 * C).long(), 0, C - 1)

        valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        if valid.sum() == 0:
            return torch.zeros((H, W, C), device=device, dtype=torch.float)

        x = x[valid]
        y = y[valid]
        p = p[valid]
        bin_idx = bin_idx[valid]

        # lin = ((y * W + x) * C + bin)
        lin = (y * W + x) * C + bin_idx  # (N,)

        flat = torch.bincount(lin, weights=p, minlength=H * W * C).to(device=device)

        # flat = torch.zeros(H * W * C, device=device, dtype=torch.float)
        # flat.scatter_add_(0, lin, p)

        event_stack = flat.view(H, W, C)
        return event_stack

class EventGraph(EventRepresentation):
    def __init__(self,):
        """
        :param input_size: (C, H, W)
        """
        self.params = {"r": 5.0, "d_max": 32, "n_samples": 100000, "sampling": True}

    def convert(self, events):
        with torch.no_grad():
            t = events['t'].cpu().numpy()
            x0 = events['x'].int()
            y0 = events['y'].int()
            p0 = 2*events['p'].int()-1
            t0 = events['t']
            x, pos = p0, torch.stack([x0,y0,t0], dim = 1)
            data = Data(x=x, pos=pos)
            #data.edge_index = radius_graph(data.pos, r=self.params["r"], max_num_neighbors=self.params["d_max"])
            import pdb; pdb.set_trace()
            return data
        
    

def events_to_time_surface(time_surface, p, t, x, y):
    try:
        t = (t - t[0]).astype('float32')
        t = (t/t[-1])
        x = x.astype('float32')
        y = y.astype('float32')
        pol = p.astype('float32')
        event_data_torch = {
            'p': torch.from_numpy(pol).cuda(),
            't': torch.from_numpy(t).cuda(),
            'x': torch.from_numpy(x).cuda(),
            'y': torch.from_numpy(y).cuda(),
        }
        return time_surface.convert(event_data_torch)
    except:
        return time_surface.time_surface
    

def events_to_speed_invariant_time_surface(time_surface, p, t, x, y):
    try:
        t = (t - t[0]).astype('float32')
        denom = t[-1]
        if abs(denom) > 1e-12:
            t = t / denom
        else:
            t = np.zeros_like(t)

        H, W, C = time_surface.input_size
        out = _speed_invariant_time_surface_kernel(
            x.astype(np.int64),
            y.astype(np.int64),
            p.astype(np.int64),
            t.astype(np.float32),
            H,
            W,
            C,
            time_surface.radius,
            time_surface.normalize,
        )
        return torch.from_numpy(np.ascontiguousarray(out))
    except Exception as e:
        print(f"Speed invariant time surface failed: {e}", flush=True)
        return time_surface.time_surface


def events_to_event_stack(event_stack, p, t, x, y):
    try:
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
        return event_stack.convert(event_data_torch)
    except:
        return event_stack.event_stack


def events_to_voxel_grid(voxel_grid, p, t, x, y):
    try:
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
        return voxel_grid.convert(event_data_torch)
    except:
        return voxel_grid.voxel_grid

def events_to_graph(event_graph, p, t, x, y):
    beta = 0.5e-5
    t = (t-min(t)).astype('float32')*beta
    x = x.astype('float32')
    y = y.astype('float32')
    pol = p.astype('float32')
    event_data_torch = {
        'p': torch.from_numpy(pol),
        't': torch.from_numpy(t),
        'x': torch.from_numpy(x),
        'y': torch.from_numpy(y),
    }
    return event_graph.convert(event_data_torch)
    

def blosc_opts(complevel=1, complib="blosc:zstd", shuffle="byte"):
    # Inspired by: https://github.com/h5py/h5py/issues/611#issuecomment-353694301
    # More info on options: https://github.com/Blosc/c-blosc/blob/7435f28dd08606bd51ab42b49b0e654547becac4/blosc/blosc.h#L55-L79
    shuffle = 2 if shuffle == "bit" else 1 if shuffle == "byte" else 0
    compressors = ["blosclz", "lz4", "lz4hc", "snappy", "zlib", "zstd"]
    complib = ["blosc:" + c for c in compressors].index(complib)
    args = {
        "compression": 32001,
        "compression_opts": (0, 0, 0, 0, complevel, shuffle, complib),
    }
    if shuffle > 0:
        # Do not use h5py shuffle if blosc shuffle is enabled.
        args["shuffle"] = False
    return args

def process_seq_dir_graph(seq_dir, ts, dt=20):
    events_h5_path = os.path.join(seq_dir, "events", "events.h5")
    start = time.time()
    if not os.path.exists(events_h5_path):
        return
    with h5py.File(events_h5_path, "r") as f:
        time_start = 0
        time_end = f['t'][-1]
        while time_start < (time_end / 1000):
            start_ind = f['ms_to_idx'][time_start]
            try:
                end_ind = f['ms_to_idx'][time_start + dt]
            except:
                end_ind = None
            ts_tensor = events_to_graph(ts,
                                               f['p'][start_ind:end_ind],
                                               f['t'][start_ind:end_ind],
                                               f['x'][start_ind:end_ind],
                                               f['y'][start_ind:end_ind])
            #out_dir = os.path.join(seq_dir, "events", "0.0100", "event_graph")
            out_dir = os.path.join(seq_dir, "events", "0.0100", "time_surfaces_v2_5")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{int(time_start*1000):07d}.bin")
            #with h5py.File(out_path, "w") as fout:
            #    fout.create_dataset("time_surface", data=ts_tensor.cpu().numpy(), compression="gzip")
            torch.save(ts_tensor.to("cpu"), out_path)
            time_start += dt
    print(f"Finished: {seq_dir}, time taken: {time.time() - start:.2f} seconds")

def process_seq_dir_by_number(seq_dir, ts, d_n=3000, event_prefix= "events", for_test =0):
    events_h5_path = os.path.join(seq_dir, event_prefix, "events.h5")
    start = time.time()
    if not os.path.exists(events_h5_path):
        return
    with h5py.File(events_h5_path, "r") as f:
        idx_start = 0
        idx_from_0 = for_test
        idx_end = len(f['t'][:])-1
        while idx_start < idx_end:
            start_ind = idx_start
            end_ind = start_ind + d_n 
            ts_tensor = events_to_time_surface(ts,
                                               f['p'][start_ind:end_ind],
                                               f['t'][start_ind:end_ind],
                                               f['x'][start_ind:end_ind],
                                               f['y'][start_ind:end_ind])
            #out_dir = os.path.join(seq_dir, "events", "0.0100", "event_graph")
            dt_str = f"{d_n:.4f}"
            out_dir = os.path.join(seq_dir, event_prefix, dt_str, "time_surfaces_v2_5")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{int(time_from_0*1000):08d}.h5")
            with h5py.File(out_path, "w") as fout:
               fout.create_dataset("time_surface", data=ts_tensor.cpu().numpy(), compression="gzip")
            #torch.save(ts_tensor.to("cpu"), out_path)
            time_start += dt
            time_from_0 += dt
    print(f"Finished: {seq_dir}, time taken: {time.time() - start:.2f} seconds")

def process_seq_dir(seq_dir, ts, dt=20, event_prefix= "events", for_test =0):
    events_h5_path = os.path.join(seq_dir, event_prefix, "events.h5")
    start = time.time()
    # import pdb; pdb.set_trace()
    if not os.path.exists(events_h5_path):
        return
    with h5py.File(events_h5_path, "r") as f:
        time_start = int(f['t'][0] / 1000)
        time_from_0 = for_test
        time_end = f['t'][-1]
        while time_start < (time_end / 1000):
            if time_start>=len(f['ms_to_idx']):
                time_start += dt
                time_from_0 += dt
                continue
            start_ind = f['ms_to_idx'][time_start]
            try:
                end_ind = f['ms_to_idx'][time_start + dt]
            except:
                end_ind = None
            ts_tensor = events_to_time_surface(ts,
                                               f['p'][start_ind:end_ind],
                                               f['t'][start_ind:end_ind],
                                               f['x'][start_ind:end_ind],
                                               f['y'][start_ind:end_ind])
            #out_dir = os.path.join(seq_dir, "events", "0.0100", "event_graph")
            dt_str = f"{dt/1000:.4f}"
            out_dir = os.path.join(seq_dir, event_prefix, dt_str, "time_surfaces_v2_5")
            # out_dir = os.path.join(seq_dir, event_prefix, dt_str, "event_stack")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{int(time_from_0*1000):07d}.h5")
            with h5py.File(out_path, "w") as fout:
               fout.create_dataset("time_surface", data=ts_tensor.cpu().numpy(), compression="gzip")
            #    fout.create_dataset("event_stack", data=ts_tensor.cpu().numpy(), compression="gzip")
            #torch.save(ts_tensor.to("cpu"), out_path)
            time_start += dt
            time_from_0 += dt
    print(f"Finished: {seq_dir}, time taken: {time.time() - start:.2f} seconds")

def process_seq_dir_speed_invariant(seq_dir, ts, dt=20, event_prefix= "events", for_test =0):
    events_h5_path = os.path.join(seq_dir, event_prefix, "events.h5")
    start = time.time()
    if not os.path.exists(events_h5_path):
        return
    with h5py.File(events_h5_path, "r") as f:
        time_start = int(f['t'][0] / 1000)
        time_from_0 = for_test
        time_end = f['t'][-1]
        while time_start < (time_end / 1000):
            if time_start>=len(f['ms_to_idx']):
                time_start += dt
                time_from_0 += dt
                continue
            start_ind = f['ms_to_idx'][time_start]
            try:
                end_ind = f['ms_to_idx'][time_start + dt]
            except:
                end_ind = None
            ts_tensor = events_to_speed_invariant_time_surface(ts,
                                               f['p'][start_ind:end_ind],
                                               f['t'][start_ind:end_ind],
                                               f['x'][start_ind:end_ind],
                                               f['y'][start_ind:end_ind])
            dt_str = f"{dt/1000:.4f}"
            out_dir = os.path.join(seq_dir, event_prefix, dt_str, "speed_invariant_time_surfaces_v2_5")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{int(time_from_0*1000):07d}.h5")
            with h5py.File(out_path, "w") as fout:
               fout.create_dataset("time_surface", data=ts_tensor.cpu().numpy(), compression="gzip")
            print(f"Saved speed invariant time surface: {out_path}", flush=True)
            time_start += dt
            time_from_0 += dt
    print(f"Finished: {seq_dir}, time taken: {time.time() - start:.2f} seconds")

def process_seq_dir_voxel(seq_dir, ts, dt=20, event_prefix= "events", for_test =0):
    events_h5_path = os.path.join(seq_dir, event_prefix, "events.h5")
    start = time.time()
    # import pdb; pdb.set_trace()
    if not os.path.exists(events_h5_path):
        return
    with h5py.File(events_h5_path, "r") as f:
        time_start = int(f['t'][0] / 1000)
        time_from_0 = for_test
        time_end = f['t'][-1]
        while time_start < (time_end / 1000):
            if time_start>=len(f['ms_to_idx']):
                time_start += dt
                time_from_0 += dt
                continue
            start_ind = f['ms_to_idx'][time_start]
            try:
                end_ind = f['ms_to_idx'][time_start + dt]
            except:
                end_ind = None
            ts_tensor = events_to_voxel_grid(ts,
                                               f['p'][start_ind:end_ind],
                                               f['t'][start_ind:end_ind],
                                               f['x'][start_ind:end_ind],
                                               f['y'][start_ind:end_ind])
            #out_dir = os.path.join(seq_dir, "events", "0.0100", "event_graph")
            dt_str = f"{dt/1000:.4f}"
            out_dir = os.path.join(seq_dir, event_prefix, dt_str, "voxel_grid")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{int(time_from_0*1000):07d}.h5")
            with h5py.File(out_path, "w") as fout:
               fout.create_dataset("voxel_grid", data=ts_tensor.cpu().numpy(), compression="gzip")
            #torch.save(ts_tensor.to("cpu"), out_path)
            time_start += dt
            time_from_0 += dt
    print(f"Finished: {seq_dir}, time taken: {time.time() - start:.2f} seconds")

def process_seq_dir_async(seq_dir, ts, dt=20, event_prefix= "events", for_test = 0):
    events_h5_path = os.path.join(seq_dir, event_prefix, "events.h5")
    start = time.time()
    if not os.path.exists(events_h5_path):
        return
    with h5py.File(events_h5_path, "r") as f:
        time_start = int(f['t'][0] / 1000)
        time_end = f['t'][-1]
        time_start_async = time_start
        timestamp = []
        file_name_list = []

        while (time_start_async < (time_end /1000)):
            timestamp.append(time_start_async)
            start_ind = f['ms_to_idx'][time_start_async]
            try:
                end_ind = f['ms_to_idx'][time_start_async + dt]
            except:
                end_ind = None
            time_start_async +=dt
            

        idx_list = [f['ms_to_idx'][t] for t in timestamp]
        i = 0
        while i<len(idx_list)-1:
            dt_str = f"{dt/1000:.4f}"
            out_dir = os.path.join(seq_dir, f"{event_prefix}_async", dt_str, "time_surfaces_v2_5")
            os.makedirs(out_dir, exist_ok=True) 
            out_path = os.path.join(out_dir, f"{int(dt*i*1000):07d}.h5")
            start_ind = idx_list[i]
            try:
                end_ind = idx_list[i+1]
                while(start_ind == end_ind):
                    i+=1
                    end_ind = idx_list[i+1]
            except:
                end_ind = None
            ts_tensor = events_to_time_surface(ts,
                                               f['p'][start_ind:end_ind],
                                               f['t'][start_ind:end_ind],
                                               f['x'][start_ind:end_ind],
                                               f['y'][start_ind:end_ind])
            #out_dir = os.path.join(seq_dir, "events", "0.0100", "event_graph")
            file_name_list.append(out_path)
            with h5py.File(out_path, "w") as fout:
               fout.create_dataset("time_surface", data=ts_tensor.cpu().numpy(), compression="gzip")
               
            #torch.save(ts_tensor.to("cpu"), out_path)
            i += 1
        
    print(f"Finished: {seq_dir}, time taken: {time.time() - start:.2f} seconds")


def runtime(seq_dir, ts, dt=20, event_prefix= "events", for_test =0):
    events_h5_path = os.path.join(seq_dir, event_prefix, "events.h5")
    start = time.time()
    if not os.path.exists(events_h5_path):
        return
    with h5py.File(events_h5_path, "r") as f:
        time_start = int(f['t'][0] / 1000)
        time_from_0 = for_test
        time_end = f['t'][-1]
        time_list = []
        while time_start < (time_end / 1000):
            
            start_ind = f['ms_to_idx'][time_start]
            try:
                end_ind = f['ms_to_idx'][time_start + dt]
            except:
                end_ind = None
            start = time.time()
            ts_tensor = events_to_time_surface(ts,
                                               f['p'][start_ind:end_ind],
                                               f['t'][start_ind:end_ind],
                                               f['x'][start_ind:end_ind],
                                               f['y'][start_ind:end_ind])
            #out_dir = os.path.join(seq_dir, "events", "0.0100", "event_graph")
            time_list.append(time.time()-start)
            time_start += dt

    print(f"Finished: {seq_dir}, ts_number: {len(time_list)} time taken: {sum(time_list)/len(time_list)} seconds")


def test(seq_dir, ts, dt=20, event_prefix= "events"):
    events_h5_path = os.path.join(seq_dir, event_prefix, "events.h5")
    import pdb; pdb.set_trace()
    assert os.path.exists(events_h5_path)
    with h5py.File(events_h5_path, "r") as f:
        t_list = np.arange(100,115,dt)
        start_ind = [f["ms_to_idx"][t] for t in t_list[:-1]]
        end_ind = [f["ms_to_idx"][t] for t in t_list[1:]]
        ts_tensor = [events_to_event_stack(ts, f["p"][start_ind: end_ind],
                                            f['t'][start_ind: end_ind],
                                            f['x'][start_ind: end_ind],
                                            f['y'][start_ind: end_ind]) for (start_ind, end_ind) in zip(start_ind, end_ind)]


        test_tensor = events_to_event_stack(ts, f["p"][start_ind[0]: end_ind[-1]],
                                            f['t'][start_ind[0]: end_ind[-1]],
                                            f['x'][start_ind[0]: end_ind[-1]],
                                            f['y'][start_ind[0]: end_ind[-1]])
        
    
    res_test = concat_es(ts_tensor, len(ts_tensor))
    import pdb; pdb.set_trace()
    print("hi")

def concat_ts(ts_list, n):
    import pdb; pdb.set_trace()
    ts_tensor = torch.stack(ts_list, dim = -1) #H, W, C, n 
    offset = torch.linspace(0, 1, n+1, device=ts_tensor.device)[:-1][None,None, None,:]
    ts_tensor = torch.where(ts_tensor>0, ts_tensor/n+offset, torch.zeros_like(ts_tensor))
    H, W, C,_ = ts_tensor.shape
    assert C//2*2 == C
    ts_tensor = ts_tensor.reshape(H, W, C//2, 2, n).permute(0,1,3,4,2).flatten(3,4)
    ts_tensor = ts_tensor.reshape(H, W, 2, C//2, -1).max(dim=4)[0].permute(0,1,3,2).flatten(2,3)
    return ts_tensor

def concat_es(es_list, n):
    import pdb; pdb.set_trace()
    ts_tensor = torch.stack(es_list, dim = -1) #H, W, C, n 
    # offset = torch.linspace(0, 1, n+1, device=ts_tensor.device)[:-1][None,None, None,:]
    # ts_tensor = torch.where(ts_tensor>0, ts_tensor/n+offset, torch.zeros_like(ts_tensor))
    H, W, C,_ = ts_tensor.shape
    ts_tensor = ts_tensor.permute(0,1,3,2).flatten(2,3)
    ts_tensor = ts_tensor.reshape(H, W, C, n).sum(dim=3)
    return ts_tensor


def warmup_speed_invariant_time_surface(ts):
    H, W, C = ts.input_size
    _speed_invariant_time_surface_kernel(
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0.0], dtype=np.float32),
        H,
        W,
        C,
        ts.radius,
        ts.normalize,
    )


if __name__ == '__main__':
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_dir = f"{_ROOT}/datasets/MultiTrack/train"
    # test_dir = f"{_ROOT}/datasets/MultiTrack/test"

    # seq_dirs = [os.path.join(train_dir, d) for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    # seq_dirs = [os.path.join(train_dir, d) for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    ts = TimeSurface((480, 640, 10))
    event_prefix = "events"
    # dt=5 ms: required for GoStop RL training (configs/data/mf_rl.yaml, dt: 0.0050)
    # dt=20 ms: only needed to (re)train the inner tracker (BlinkTrack setting)
    for split_dir in [train_dir]:
        seq_dirs = [os.path.join(split_dir, d) for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
        for dt in [5, 20]:
            for seq in seq_dirs:
                process_seq_dir(seq, ts, dt, event_prefix, for_test=0)
    
    # Evaluation datasets: (dataset dir, sensor resolution (H, W, C), dt list in ms)
    # Events are read from / written to <seq>/events_syn (matches event_folder in the eval configs)
    test_sets = [
        (f"{_ROOT}/datasets/ec_subseq/", (180, 240, 10), [5, 10]),   # EC
        (f"{_ROOT}/datasets/DEFT/", (260, 346, 10), [5, 10]),        # DEFT (DAVIS346)
        (f"{_ROOT}/datasets/eds_subseq/", (480, 640, 10), [5, 2]),   # EDS
    ]
    for split_dir, input_size, dts in test_sets:
        test_ts = TimeSurface(input_size)
        seq_dirs = [os.path.join(split_dir, d) for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
        for dt in dts:
            for seq in seq_dirs:
                process_seq_dir(seq, test_ts, dt, "events_syn", for_test=dt)

    # print(f"Speed invariant time surface backend: {'numba' if NUMBA_AVAILABLE else 'python'}", flush=True)
    # warmup_speed_invariant_time_surface(ts)
    # with ThreadPoolExecutor(max_workers=8) as executor:
    #   futures = [executor.submit(process_seq_dir_speed_invariant, seq_dir, ts, dt, event_prefix) for seq_dir in seq_dirs]
    #   for future in as_completed(futures):
    #       future.result() 
    # runtime(seq_dirs[0], ts, dt=dt,event_prefix=event_prefix)
    # test(seq_dirs[0], ts, dt=5,event_prefix=event_prefix)
