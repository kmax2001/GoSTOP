import sys
import os
import tqdm
import math
import hydra
import torch
import numpy as np
import random
import pickle
import torch.nn.functional as F

from tqdm import tqdm
from glob import glob
from typing import Iterator, Sequence
from pathlib import Path
from datetime import datetime
from functools import partial
from dataclasses import dataclass
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import Sampler

from scipy.spatial.transform import Rotation

parent = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(parent)
svo_lib_build_path = os.path.join('svo-lib/build/svo_env')
sys.path.append(svo_lib_build_path)
import gymnasium as gym
from gymnasium import spaces
from typing import Any, List, Type
from stable_baselines3.common.vec_env.base_vec_env import (
    VecEnv,
    VecEnvIndices,
    VecEnvObs,
    VecEnvStepReturn,
)
from stable_baselines3.common.env_checker import check_env
from util.running_mean_std import RunningMeanStd
from util.vis import event_voxel_to_rgb, time_surface_to_rgb
from util.cfg import propagate_keys
from util.data import get_patch_voxel, read_input, concat_ts, concat_es, get_patch_voxel_from_raw
from util.augment import augment_input, augment_rotation, augment_rotation_2, augment_scale, augment_scale_2, augment_track, unaugment_rotation, unaugment_scale
from script.vis.vis_evaluate_result import draw_traj, make_video
from scipy.interpolate import interp1d
from util.reward import *
from loader.loader_defaults_rl import CustomVecEnv

import cv2
import pdb
import random
import time

MAX_ROTATION_ANGLE = 15
MAX_SCALE_CHANGE_PERCENTAGE = 20
MAX_PERSPECTIVE_THETA = 0.01
MAX_TRANSLATION = 3
GT_TRANSLATION_MULTIPLE = 0
TIME_TRANSLATION = 0
LOST_FRAME = [-1, -1]
LOST_TRANSLATION = [0, 0]

class TrackData:
    """
    Dataloader for a single feature track. Returns input patches and displacement labels relative to
    the current feature location. Current feature location is either updated manually via accumulate_y_hat()
    or automatically via the ground-truth displacement.
    """

    def __init__(self, track_tuple, config):
        """
        Dataset for a single feature track
        :param track_tuple: (Path to track.gt.txt, track_id)
        :param config:
        """
        self.config = config

        # Track augmentation (disabled atm)
        self.flipped_lr, self.flipped_ud, self.rotation_angle = False, False, 0
        self.last_aug_angle, self.last_aug_scale = 0.0, 1.0
        self.cur_angle, self.cur_scale = None, None

        # Get input paths
        self.frame_paths = config.frame_paths
        self.event_paths = config.event_paths
        self.min_dt = config.dt
        self.max_stack = config.n_steps
        self.max_stack = 50
        self.n_steps = config.n_steps
        

        # Input and Labels
        ref_input = read_input(self.frame_paths[0], "grayscale")
        ref_input_vis = read_input(self.frame_paths[0],"color")

        self.track_path, self.track_idx = track_tuple
        track_data = np.genfromtxt(self.track_path)
        self.track_data = track_data[track_data[:, 0] == self.track_idx, 2:4]
        self.track_vis = (track_data[track_data[:, 0] == self.track_idx, 4:] == 1).astype(bool)
        self.track_data_with_t = track_data[track_data[:, 0] == self.track_idx, 1:]

        self.interp_gt_x = interp1d(self.track_data_with_t[:,0], self.track_data_with_t[:,1])
        self.interp_gt_y = interp1d(self.track_data_with_t[:,0], self.track_data_with_t[:,2])
        self.interp_gt_vis = interp1d(self.track_data_with_t[:,0], self.track_vis[:,0])

        
        if self.track_vis.size == 0:
            self.track_vis = np.ones_like((track_data[track_data[:, 0] == self.track_idx, 2:3])).astype(bool)


        self.u_center = self.track_data[0, :]
        self.u_center_gt = self.track_data[0, :]
        self.u_center_init = self.track_data[0, :]

        self.x_ref = get_patch_voxel(ref_input, self.u_center, config.patch_size)
        self.x_ref_2 = get_patch_voxel(ref_input, self.u_center, config.patch_size * 2)
        self.x_ref_2_vis = get_patch_voxel(ref_input_vis, self.u_center, config.patch_size * 2)

        # Pathing for input data
        self.seq_name = Path(self.track_path).parents[1].stem

        # Operational
        self.time_idx = 0
        self.auto_update_center = False

        # Representation-specific Settings
        if "grayscale" in config.representation:
            self.channels_in_per_patch = 1
        elif "event_stack" in config.representation:
            self.channels_in_per_patch = 10
        elif "voxel_grid" in config.representation:
            self.channels_in_per_patch  = 10
        else:
            self.channels_in_per_patch = int(config.representation[-1])
            # in v2, we have separate temporal bins for each event polarity
            if "v2" in config.representation:
                self.channels_in_per_patch *= 2

        self.lost_frame = np.random.randint(LOST_FRAME[0], LOST_FRAME[1] + 1)
        raw_event_path = self.event_paths[0] if isinstance(self.event_paths, list) else self.event_paths
        self.raw_event_path = raw_event_path
        self.current_stack = 0
        raw_event = read_input(raw_event_path, "raw")
        try:
            self.data_x = raw_event["x"][:]
            self.data_y = raw_event["y"][:]
            self.data_t = raw_event["t"][:]
            self.data_p = raw_event["p"][:]
            self.idx_map = raw_event["ms_to_idx"][:]
        finally:
            raw_event.close()
        self.stacked_ts_image_cache = np.zeros((self.config.patch_size * 2, self.config.patch_size * 2, 3))
        
        


    def reset(self):
        self.current_stack = 0
        self.time_idx = 0
        self.u_center = self.u_center_init
        self.cur_angle = None
        self.cur_scale = None

    def reset_random(self):
        self.stacked_event_x = []
        self.stacked_event_x  = []
        self.time_idx = 0 
        start_n = 5 #TODO implement Random state initialization 
        self.cur_angle = None
        self.cur_scale = None

        for _ in range(start_n):
            self.time_idx += 1
            self.t = self.time_idx * self.min_dt
            
            self.u_center = np.rint(self.u_center)
            self.u_center_gt = np.array([self.interp_gt_x(self.t), self.interp_gt_y(self.t)])

            # Update total flow     
            input_1 = read_input(
                self.event_paths[self.time_idx-1], self.config.representation
            )
            x = get_patch_voxel(input_1, self.u_center, self.config.patch_size)
            xx = get_patch_voxel(input_1, self.u_center, self.config.patch_size * 2)
            if hasattr(input_1, "close"):
                input_1.close()
            self.stacked_event_x.append(x)
            self.stacked_event_xx.append(xx)
            if self.config.augment:
                (
                    x[0 : self.channels_in_per_patch, :, :],
                    xx[0 : self.channels_in_per_patch, :, :],
                    y,
                    self.last_aug_scaling
                ) = augment_scale_2(
                    x[0 : self.channels_in_per_patch, :, :],
                    xx[0 : self.channels_in_per_patch, :, :],
                    y,
                    max_scale_percentage=MAX_SCALE_CHANGE_PERCENTAGE, cur_scale=self.cur_scale
                )
                self.cur_scale = self.last_aug_scaling
                (
                    x[0 : self.channels_in_per_patch, :, :],
                    xx[0 : self.channels_in_per_patch, :, :],
                    y,
                    self.last_aug_angle,
                ) = augment_rotation_2(
                    x[0 : self.channels_in_per_patch, :, :],
                    xx[0 : self.channels_in_per_patch, :, :],
                    y,
                    max_rotation_deg=MAX_ROTATION_ANGLE, cur_angle= self.cur_angle
                )
                self.cur_angle = self.last_aug_angle




    def set_current(self, idx):
        self.time_idx = idx
        self.u_center = self.track_data[self.time_idx * self.index_multiplier, :]
        self.u_center_gt = self.track_data[self.time_idx * self.index_multiplier, :]

    def accumulate_y_hat(self, y_hat):
        """
        Accumulate predicted flows if using predictions instead of gt patches
        :param y_hat: 2-element Tensor
        """
        # Disregard confidence
        y_hat = y_hat[:2]

        # Unaugment the predicted label
        if self.config.augment:
            # y_hat = unaugment_perspective(y_hat.detach().cpu(), self.last_aug_perspective[0], self.last_aug_perspective[1])
            y_hat = unaugment_rotation(y_hat.detach().cpu(), self.last_aug_angle)
            y_hat = unaugment_scale(y_hat, self.last_aug_scale)

            # Translation augmentation
            y_hat += (2 * torch.rand_like(y_hat) - 1) * (MAX_TRANSLATION + TIME_TRANSLATION * self.time_idx)


        self.u_center += y_hat.detach().cpu().numpy().reshape((2,))

    def get_current_gt_displacement(self):
        raise NotImplementedError
        return self.track_data[self.time_idx * self.index_multiplier, :] - self.track_data[(self.time_idx - 1) * self.index_multiplier, :]
    
    def get_gt_at_t(self, t):
        return np.array([self.interp_gt_x(t), self.interp_gt_y(t)])
    
    def get_prev_gt(self):
        return np.array([self.interp_gt_x((self.time_idx-1)*self.min_dt), self.interp_gt_y((self.time_idx-1)*self.min_dt)])
    
    def get_next_gt_displacement(self):
        raise NotImplementedError
        return self.track_data[(self.time_idx + 1) * self.index_multiplier, :] - self.track_data[self.time_idx * self.index_multiplier, :]
    
    def stacked_ts_image(self):
        if self.current_stack > 0:
            return self.stacked_ts_image_cache
        return np.zeros((self.config.patch_size * 2, self.config.patch_size * 2, 3))
    
    def get_next_2_debug(self, new_data, info):
        
        
        time_dict = {}
        # if self.x_ref_2 is None:
        #     self.x_ref_2 = get_patch_voxel(self.ref_input, self.u_center, self.config.patch_size * 2)

        # Increment time
        self.time_idx += 1
        self.t = self.time_idx * self.min_dt
        
        if new_data or self.current_stack == self.max_stack:
            self.current_stack = 0
            self.cur_angle = None
            self.cur_scale = None
        self.current_stack += 1
        
        # gt augment
        if GT_TRANSLATION_MULTIPLE != 0:
            gt_displacement = self.get_current_gt_displacement()
            self.u_center -= GT_TRANSLATION_MULTIPLE * gt_displacement

        if self.time_idx == self.lost_frame:
            self.u_center += (2 * np.random.rand(2) - 1) * np.random.uniform(LOST_TRANSLATION[0], LOST_TRANSLATION[1])

        # Round feature location to accommodate get_patch_voxel
        self.u_center = np.rint(self.u_center)
        
        # Update gt location
        self.u_center_gt = np.array([self.interp_gt_x(self.t), self.interp_gt_y(self.t)])

        # Update total flow
        y = (self.u_center_gt - self.u_center).astype(np.float32)
        y = torch.from_numpy(y)
        next_center_gt = self.u_center_gt
        current_center_gt = np.array([self.interp_gt_x(self.t - self.min_dt), self.interp_gt_y(self.t - self.min_dt)])
        

        # Get patch inputs for event representation
        start_ind = int(self.min_dt * (self.time_idx - self.current_stack) * 1000)
        end_ind = int(self.min_dt * self.time_idx * 1000)
        start_ind = self.idx_map[start_ind]
        end_ind = self.idx_map[end_ind]
        time1 = time.time()

        try:
            x = get_patch_voxel_from_raw(
                self.data_x[start_ind:end_ind],
                self.data_y[start_ind:end_ind],
                self.data_p[start_ind:end_ind],
                self.data_t[start_ind:end_ind],
                self.u_center,
                self.config.patch_size,
                (480, 640, 10),
            )
            xx = get_patch_voxel_from_raw(
                self.data_x[start_ind:end_ind],
                self.data_y[start_ind:end_ind],
                self.data_p[start_ind:end_ind],
                self.data_t[start_ind:end_ind],
                self.u_center,
                self.config.patch_size * 2,
                (480, 640, 10),
            )
        except:
            print(f"bug dir: {self.raw_event_path}")
            print(f"bug index: {self.time_idx}")
        time2 = time.time()
        if self.current_stack > 0:
            self.stacked_ts_image_cache = event_voxel_to_rgb(xx.cpu().numpy())
        else:
            self.stacked_ts_image_cache = np.zeros((self.config.patch_size * 2, self.config.patch_size * 2, 3))

        # patch_vis = np.zeros((self.config.patch_size*2, self.config.patch_size*2*2, 3))
        # patch_vis[:,:self.config.patch_size*2] = time_surface_to_rgb(xx.cpu().numpy())
        # patch_vis[:,self.config.patch_size*2:] = np.transpose(self.x_ref_2_vis, (1,2,0))*255
        
        x = torch.cat([x, self.x_ref], dim=0)
        xx = torch.cat([xx, self.x_ref_2], dim=0)
        
        # Augmentation

        if self.config.augment:
            (
                x[0 : self.channels_in_per_patch, :, :],
                xx[0 : self.channels_in_per_patch, :, :],
                y,
                self.last_aug_scaling
            ) = augment_scale_2(
                x[0 : self.channels_in_per_patch, :, :],
                xx[0 : self.channels_in_per_patch, :, :],
                y,
                max_scale_percentage=MAX_SCALE_CHANGE_PERCENTAGE, cur_scale=self.cur_scale
            )
            self.cur_scale = self.last_aug_scaling
            (
                x[0 : self.channels_in_per_patch, :, :],
                xx[0 : self.channels_in_per_patch, :, :],
                y,
                self.last_aug_angle,
            ) = augment_rotation_2(
                x[0 : self.channels_in_per_patch, :, :],
                xx[0 : self.channels_in_per_patch, :, :],
                y,
                max_rotation_deg=MAX_ROTATION_ANGLE, cur_angle= self.cur_angle
            )
            self.cur_angle = self.last_aug_angle
            # x[0:self.channels_in_per_patch, :, :], y, self.last_aug_perspective = augment_perspective(x[0:self.channels_in_per_patch, :, :], y,
            #                                                                                           theta=MAX_PERSPECTIVE_THETA)

        # Update center location for next patch
        if self.auto_update_center:
            self.u_center = self.u_center + y.numpy().reshape((2,))


        # loss = np.linalg.norm(self.u_center-current_center_gt)
        # text = f"{self.seq_name.split('_')[-1]}_{self.track_idx}_{self.index_multiplier*0.01*(self.time_idx-1):.3f}_{loss:0.1f}"
        # cv2.putText(
        # )
        # Minor Processing Steps
        x = torch.unsqueeze(x, 0)
        xx = torch.unsqueeze(xx, 0)
        y = torch.unsqueeze(y, 0)

        vis = np.zeros((1,))
        vis[:] = self.interp_gt_vis(self.t) >= 0.5
        vis = torch.from_numpy(vis)
        vis = torch.unsqueeze(vis, 0)
        time_dict["read_ts"] = time2-time1
        time_dict["concat_ts"] = 0.0
        info["scene_name"] = f"{self.seq_name.split('_')[-1]}_{self.track_idx}"
        info["time_elapsed"] = time_dict
        info["next_center_gt"] = next_center_gt
        info["time_idx"] = self.time_idx
        info["patch_size"] = self.config.patch_size*2
        info["done"] = (self.time_idx > self.n_steps)
        info["vis"] = vis.numpy() #array( 1, 1)
        info["left_norm"] = np.array((self.n_steps - self.time_idx) / self.n_steps ).reshape(1,-1) #array (1,1)
        info["y"] = y.numpy() #array (1, 2)
        info["gt_movement"] = (self.u_center_gt - current_center_gt).reshape(1,-1) #array (1, 2)
        # info["xx_debug"] = xx.numpy()[0] #array (1, C, H, W)
        # info["cur_ts"] = torch.cat([self.stacked_event_xx[-1], self.x_ref_2], dim=0)
        # info["ref_xx"] = self.x_ref_2.numpy() #array (C, H, W)
        return x, xx, y, vis, info


@dataclass
class TrackDataConfig:
    track_tuples = []
    frame_paths: list
    event_paths: list
    patch_size: int
    representation: str
    track_name: str
    augment: bool
    n_steps: int
    dt: float


def retrieve_track_tuples_with_filter(extra_dir, track_name):
    track_tuples = []
    for extra_seq_dir in tqdm(extra_dir.iterdir(), desc="Fetching track paths..."):
        # Ignore hidden dirs
        if str(extra_seq_dir.stem).startswith("."):
            continue

        # Check if has valid tracks
        track_path = os.path.join(str(extra_seq_dir), "tracks", f"{track_name}.gt.txt")
        if not os.path.exists(track_path):
            continue

        # Store paths
        track_data = np.genfromtxt(track_path)
        if track_data.size == 0:
            continue
        n_tracks = len(np.unique(track_data[:, 0]))
        for track_idx in range(n_tracks):
            vis = track_data[track_data[:,0] == track_idx][:,4]
            if 0 in vis:
                continue
            track_tuples.append((track_path, track_idx))

    return track_tuples

def retrieve_track_tuples(extra_dir, track_name):
    track_tuples = []

    for extra_seq_dir in tqdm(extra_dir.iterdir(), desc="Fetching track paths..."):
        # Ignore hidden dirs
        if str(extra_seq_dir.stem).startswith("."):
            continue

        # Check if has valid tracks
        track_path = os.path.join(str(extra_seq_dir), "tracks", f"{track_name}.gt.txt")
        if not os.path.exists(track_path):
            continue

        # Store paths
        track_data = np.genfromtxt(track_path)
        if track_data.size == 0:
            continue
        n_tracks = len(np.unique(track_data[:, 0]))
        for track_idx in range(n_tracks):
            track_tuples.append((track_path, track_idx))

    return track_tuples
def recurrent_collate(batch_dataloaders):
    return batch_dataloaders

class SubSequenceRandomSampler(Sampler[int]):
    r"""Samples elements randomly from a given list of indices, without replacement.

    Args:
        indices (sequence): a sequence of indices
        generator (Generator): Generator used in sampling.
    """
    indices: Sequence[int]

    def __init__(self, indices: Sequence[int], batch_size=32, test=False, seed=None) -> None:
        self.indices = indices
        self.batch_size = batch_size
        self.test = test
        self.seed = seed
        self.generator = None
        if seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(seed)

    def __iter__(self) -> Iterator[int]:
        # n_samples_per_seq = 8
        n_samples_per_seq = self.batch_size
        if self.seed is not None:
            self.generator.manual_seed(self.seed)
        if not self.test:
            shifted_start = torch.randint(n_samples_per_seq, [1])
            shifted_indices = self.indices[shifted_start:] + self.indices[:shifted_start]
            for i in torch.randperm(math.ceil(len(self.indices) / n_samples_per_seq), generator= self.generator):
                i_idx = i * n_samples_per_seq

                for i_yield in range(i_idx, min(i_idx + n_samples_per_seq, self.__len__())):
                    yield shifted_indices[i_yield]
        else:
            for i in range(math.ceil(len(self.indices) / n_samples_per_seq)):
                i_idx = i * n_samples_per_seq

                for i_yield in range(i_idx, min(i_idx + n_samples_per_seq, self.__len__())):
                    yield self.indices[i_yield]


    def __len__(self) -> int:
        return len(self.indices)
class TrackDataset(Dataset):
    """
    Dataloader for a collection of feature tracks. __getitem__ returns an instance of TrackData.
    """

    def __init__(
        self,
        track_tuples,
        get_frame_paths_fn,
        get_event_paths_fn,
        augment=False,
        patch_size=31,
        track_name="shitomasi_custom_v5",
        representation="time_surfaces_v2_5",
        n_steps=95, dt = 0.005
    ):
        super(TrackDataset, self).__init__()
        self.track_tuples = track_tuples
        self.get_frame_paths_fn = get_frame_paths_fn #get_frame_paths
        self.get_event_paths_fn = get_event_paths_fn
        self.patch_size = patch_size
        self.track_name = track_name
        self.representation = representation
        self.augment = augment
        self.n_steps = n_steps
        self.dt = dt
        print(f"Initialized recurrent dataset with {len(self.track_tuples)} tracks.")

    def __len__(self):
        return len(self.track_tuples)

    def __getitem__(self, idx_track):
        # print(f"Getting item {idx_track}/{len(self.track_tuples)}")
        track_tuple = self.track_tuples[idx_track] 
        event_path, dt = self.get_event_paths_fn(track_tuple[0], self.representation)
        data_config = TrackDataConfig(
            self.get_frame_paths_fn(track_tuple[0]), 
            event_path,
            self.patch_size,
            self.representation,
            self.track_name,
            self.augment,
            self.n_steps,
            dt
        )
        return TrackData(track_tuple, data_config)

class VecMF(CustomVecEnv):
    """Custom Environment that follows gym interface."""
    def __init__(self, data_dir, extra_dir, dt=0.01, num_workers=0, patch_size=31, augment=False, n_train=30000, n_val=1000, track_name="shitomasi_custom", 
                 representation='time_surfaces_v2_1', mixed_dt=False, force_shuffle=False, displacement_augment=0.0, time_augment=0, lost_augment=None, version='origin', 
                 num_envs=8, mode=None, reward_config=None, dataset='tartanair', n_steps = 95, reward_f='',obs_dict = None, **kwargs):
        # random.seed(1234)
        self.num_envs = num_envs

        super().__init__(obs_dict) 
        
        self.mode = mode
        self.reward_coefficients = {}

        self.obs_dim = self.agent_obs_dim
        self.action_space = spaces.Discrete(2)
        self.num_workers = num_workers
        self.n_train = n_train
        self.n_val = n_val
        self._has_prepared_data = True
        self.observations = np.zeros((self.num_envs, self.obs_dim))
        self.observations_buffer = torch.empty((self.num_envs, self.obs_dim), dtype=torch.float32, pin_memory=True)
        self.obs_numpy_view = self.observations_buffer.numpy()
        self.data_dir = Path(data_dir)
        self.extra_dir = Path(extra_dir)
        self.batch_size = num_envs
        self.augment = augment
        self.mixed_dt = mixed_dt
        self.dt = dt
        self.representation = representation
        self.patch_size = patch_size
        self.track_name = track_name
        self.n_steps = n_steps
        self.reward_function = eval(reward_f)
        self.force_shuffle = force_shuffle
        global GT_TRANSLATION_MULTIPLE
        GT_TRANSLATION_MULTIPLE = displacement_augment
        global TIME_TRANSLATION
        TIME_TRANSLATION = time_augment

        if lost_augment is not None:
            global LOST_FRAME, LOST_TRANSLATION
            LOST_FRAME = lost_augment[:2]
            LOST_TRANSLATION = lost_augment[2:]

        assert version in ['origin', 'plus']
        self.version = version

        self.dataset_train, self.dataset_val = None, None

        self.split_track_tuples = {}
        self.split_max_samples = {"train": n_train, "test": n_val}
        if "no_occ" in kwargs:
            no_occ = kwargs["no_occ"]
        else:
            no_occ = False
        for split_name in ["train", "test"]:

            cache_path = (
                self.extra_dir / split_name / ".cache" / f"{track_name}.paths.pkl"
            )
            if no_occ and split_name == "train":
                cache_path = (
                    self.extra_dir / split_name / ".cache" / f"{track_name}_no_occ.paths.pkl"
                )   

            if cache_path.exists():
                with open(str(cache_path), "rb") as cache_f:
                    track_tuples = pickle.load(cache_f)
            else:
                os.system(f'mkdir -p {self.extra_dir / split_name / ".cache" }')
                if no_occ and split_name == "train":
                    track_tuples = retrieve_track_tuples_with_filter(
                        self.extra_dir / split_name, track_name
                    )
                else:
                    track_tuples = retrieve_track_tuples(
                        self.extra_dir / split_name, track_name
                    )
                with open(str(cache_path), "wb") as cache_f:
                    pickle.dump(track_tuples, cache_f)

            # Shuffle and trim
            n_tracks = len(track_tuples)
            track_tuples_array = np.asarray(track_tuples)
            track_tuples_array = track_tuples_array[: (n_tracks // 64) * 64, :]
            track_tuples_array = track_tuples_array.reshape([(n_tracks // 64), 64, 2])
            if split_name == "train":
                rand_perm = np.random.permutation((n_tracks // 64))
            else:
                rand_perm = np.arange((n_tracks // 64))
            track_tuples_array = track_tuples_array[rand_perm, :, :].reshape(
                (n_tracks // 64) * 64, 2
            )   # may cut track from same seq
            track_tuples_array[:, 1] = track_tuples_array[:, 1].astype(int)
            track_tuples = []
            for i in range(track_tuples_array.shape[0]):
                track_tuples.append(
                    [track_tuples_array[i, 0], int(track_tuples_array[i, 1])]
                )

            if self.split_max_samples[split_name] < len(track_tuples):
                track_tuples = track_tuples[: self.split_max_samples[split_name]]
            self.split_track_tuples[split_name] = track_tuples
        
        
        self.setup()
        self.obs_encoder = None
        if self.mode == "train":
            self.env_resetter = self.make_track_iterator(self.train_dataloader())
        elif self.mode == "test":
            self.env_resetter = self.make_track_iterator(self.val_dataloader())
        

    def setup(self, stage=None):
        # Create train and val splits
        self.dataset_train = TrackDataset(
            self.split_track_tuples["train"], #[0~30000... (path, idx)]
            self.get_frame_paths,
            partial(self.get_event_paths_mixed_dt, dt=self.dt)
            if self.mixed_dt
            else partial(self.get_event_paths, dt=self.dt),
            patch_size=self.patch_size,
            track_name=self.track_name,
            representation=self.representation,
            augment=self.augment, n_steps = self.n_steps, dt = self.dt
        )
        self.dataset_val = TrackDataset(
            self.split_track_tuples["test"],
            self.get_frame_paths,
            partial(self.get_event_paths_mixed_dt, dt=self.dt)
            if self.mixed_dt
            else partial(self.get_event_paths, dt=self.dt),
            patch_size=self.patch_size,
            track_name=self.track_name,
            representation=self.representation,
            augment=False, n_steps = self.n_steps, dt = self.dt
        )

    def train_dataloader(self, strict_order=False):
        if self.force_shuffle:
            return DataLoader(
                self.dataset_train,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                drop_last=True,
                collate_fn=recurrent_collate,
                pin_memory=True,
                shuffle=True,
            )

        if strict_order:
            return DataLoader(
                self.dataset_train,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                drop_last=True,
                collate_fn=recurrent_collate,
                pin_memory=True,
            )

        subseq_sampler = SubSequenceRandomSampler(
            list(range(self.dataset_train.__len__())),
            batch_size=self.batch_size
        )
        return DataLoader(
            self.dataset_train,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            drop_last=True,
            collate_fn=recurrent_collate,
            pin_memory=True,
            sampler=subseq_sampler
        )

    def val_dataloader(self, strict_order=False):
        if self.force_shuffle:
            return DataLoader(
                self.dataset_val,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                drop_last=True,
                collate_fn=recurrent_collate,
                pin_memory=True,
                shuffle=False,#shuffle=True,
            )

        if strict_order:
            return DataLoader(
                self.dataset_val,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                drop_last=True,
                collate_fn=recurrent_collate,
                pin_memory=True,
                shuffle= False,
            )

        subseq_sampler = SubSequenceRandomSampler(
            list(range(self.dataset_val.__len__())),
            batch_size=self.batch_size, seed=1
        )

        return DataLoader(
            self.dataset_val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            drop_last=True,
            collate_fn=recurrent_collate,
            pin_memory=True, 
            sampler=subseq_sampler, shuffle=False
        )
    
    
    def load_obs_encoder(self, model):
        self.obs_encoder = model
        for p in self.obs_encoder.parameters():
            p.requires_grad = False
        self.obs_encoder.eval()
        
        
    def reset(self, seed=None, options=None, use_gt_initialization=False):
        self.envs = next(self.env_resetter)
        self.obs_encoder.reset(self.num_envs)

        # import pdb; pdb.set_trace()
        x, xx, y, vis = [], [], [], []
        self.returns = 0
        infos = []
        if hasattr(self, "prev_vector"):
            self.prev_vector = np.zeros_like(self.prev_vector)
        
        for env_idx in range(self.num_envs):
            info = {}
            try:
                info["stacked_length"] = self.envs[env_idx].current_stack
            except:
                import pdb; pdb.set_trace()
            info["ref_xx"] = self.envs[env_idx].x_ref_2.numpy()
            x_j, xx_j, y_j, vis_j, info  = self.envs[env_idx].get_next_2_debug(True, info)
            x.append(x_j)
            xx.append(xx_j)
            y.append(y_j)
            vis.append(vis_j)            
            info["stacked_length_obs"] = self.envs[env_idx].current_stack
            infos.append(info)

        
        if self.obs_encoder is None:
            raise ValueError("Observation encoder is not loaded.")
        
        # print("VecMF reset done.")
        x = torch.cat(x, dim=0).to(self.obs_encoder.device)
        xx = torch.cat(xx, dim=0).to(self.obs_encoder.device)
        y = torch.cat(y, dim=0).to(self.obs_encoder.device)
        y_pred, observations = self.current_observe_fn(x, xx, infos, np.zeros(self.num_envs))
        self.y_pred_loaded = y_pred[:, :2]
        #observations = self.normalize_obs(observations.detach().cpu().numpy())
        return observations
    
    def step(self, action):
        
        action = action.astype(np.float64)
        x, xx, y, vis = [], [], [], []
        y_gt, y_hat = [], []
        infos = []
        dones = np.zeros([self.num_envs], dtype=np.bool)
        reward = []
        for env_idx in range(self.num_envs):
            info = {}
            
            info["current_center"] = self.envs[env_idx].u_center
            info["current_center_gt"] = self.envs[env_idx].get_prev_gt()
            info["prev_ts_image"] = self.envs[env_idx].stacked_ts_image_cache
            info["stacked_length"] = self.envs[env_idx].current_stack
            info["ref_xx"] = self.envs[env_idx].x_ref_2.numpy()

            if action[env_idx]==1:
                self.envs[env_idx].accumulate_y_hat(self.y_pred_loaded[env_idx,:])
            info["next_center"] = self.envs[env_idx].u_center
            x_j, xx_j, y_j, vis_j, info  = self.envs[env_idx].get_next_2_debug(action[env_idx]==1, info)
            
            x.append(x_j)
            xx.append(xx_j)
            vis.append(vis_j)
            y_gt.append(torch.from_numpy(info["next_center_gt"]).unsqueeze(0))
            y_hat.append(torch.from_numpy(info["next_center"]).unsqueeze(0))
            y.append(y_j)
            
            info["stacked_length_obs"] = self.envs[env_idx].current_stack

            dones[env_idx] = info["done"]
            info["action"] = action[env_idx]
            infos.append(info)
    
        if self.obs_encoder is None:
            raise ValueError("Observation encoder is not loaded.")

        # reward 
        x = torch.cat(x, dim=0).to(self.obs_encoder.device)
        xx = torch.cat(xx, dim=0).to(self.obs_encoder.device)
        y = torch.cat(y, dim=0).to(self.obs_encoder.device)
        y_hat = torch.cat(y_hat, dim=0).to(self.obs_encoder.device)
        y_gt = torch.cat(y_gt,dim=0).to(self.obs_encoder.device)
        reward = self.compute_reward(y_gt, y_hat, action,infos)
        
        # encoding s'
        start = time.time()
        with torch.inference_mode():
            y_pred, observations = self.current_observe_fn(x, xx, infos, action)
        end = time.time()

        self.y_pred_loaded = y_pred[:, :2]
        time1 = time.time()
        #observations = observations.float().cpu().numpy()
        #observations = self.normalize_obs(observations)
        #normalized_reward = self.normalize_ret(reward)
        time2 = time.time()


        for env_idx in range(self.num_envs):
            infos[env_idx]["reward"] = reward[env_idx]
            infos[env_idx]["time_elapsed"]["time_infer"] = end-start

        time_for_encoding = end-start 
        time3 = time.time()
        #print(f"y time: {time1-end}, obs_time: {time2-time1}, end_time:{time3-time2}, infer time: {end-start}, ")
        # info only contains the last env's info
        return observations, reward, dones, infos
    

    def observe_map(self, x, xx):
        res = getattr(self.obs_encoder, self.observe_name)(x, xx)
        y_pred = res[0]
        observations = res[1].cpu().numpy()
        return y_pred, observations


    def compute_reward(self, y, y_hat, action, infos):
        """_summary_

        Args:
            y (_type_): _description_
            y_hat (_type_): _description_
            action (_type_): _description_
            info (_type_): _description_

        Raises:
            ValueError: _description_

        Returns:
            np.ndarray (N,): _description_

        """
        return self.reward_function(y, y_hat, action, infos)
    
    def normalize_ret(self, reward):
        self.returns = self.returns*self.gamma +reward
        if self.mode == "train":
            self.ret_rms_new.update(self.returns)
        
        normalized_reward = reward/np.sqrt(self.ret_rms_new.var + 1e-8)
        return normalized_reward
        
    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """
        Normalize observations using this VecNormalize's observations statistics.
        Calling this method does not update statistics.
        """
        if self.mode == 'train':
            import pdb; pdb.set_trace()
            self.obs_rms.update(obs[:, :self.agent_obs_dim])

        obs[:, :self.agent_obs_dim] = self._normalize_obs(obs[:, :self.agent_obs_dim], self.obs_rms)
        return obs

    def _normalize_obs(self, obs, obs_rms: RunningMeanStd):
        import pdb; pdb.set_trace()
        return (obs - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8)
    
    def unnormalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """
        Normalize observations using this VecNormalize's observations statistics.
        Calling this method does not update statistics.
        """

        obs[:, :self.agent_obs_dim_fixed] = self._unnormalize_obs(obs[:, :self.agent_obs_dim_fixed], self.obs_rms)
        return obs

    def _unnormalize_obs(self, obs, obs_rms: RunningMeanStd):
        return (np.sqrt(obs_rms.var + 1e-8) * obs) + obs_rms.mean
    
    def save_rms(self, data_path) -> None:
        np.savez(
            data_path,
            obs_mean=np.asarray(self.obs_rms.mean),
            obs_var=np.asarray(self.obs_rms.var),
            ret_mean=np.asarray(self.ret_rms.mean),
            ret_var= np.asarray(self.ret_rms.var)
        )

    def load_rms(self, data_dir) -> None:
        self.obs_mean, self.obs_var = None, None
        self.ret_mean, self.ret_var = None, None
        np_file = np.load(data_dir)

        self.obs_mean = np_file["obs_mean"]
        self.obs_var = np_file["obs_var"]

        self.ret_mean = np_file["ret_mean"]
        self.ret_var = np_file["ret_var"]

        self.obs_rms.mean = np.mean(self.obs_mean, axis=0)
        self.obs_rms.var = np.mean(self.obs_var, axis=0)
        self.ret_rms.mean = np.mean(self.ret_mean, axis=0)
        self.ret_rms.var = np.mean(self.ret_var, axis=0)


    def update_rms(self,) -> None:
        self.obs_rms = self.obs_rms_new
        self.ret_rms = self.ret_rms_new


    def get_more_data(self):
        batch_xx = []
        batch_y = []
        for env in self.envs:
            xx, y, _, _, _, _, _, _ = env.get_next_2_debug()
            batch_xx.append(xx)
            batch_y.append(y)
        batch_xx = torch.cat(batch_xx, dim=0).numpy()
        batch_y = torch.cat(batch_y, dim=0).numpy()
        return batch_xx, batch_y
        
    
    def get_frame_paths(self, track_path):
        images_dir = Path(
            os.path.split(track_path)[0]
            .replace("_extra", "")
            .replace("tracks", "images")
        )
        return sorted(glob(str(images_dir / "*.png")))
        

    def get_event_paths_mixed_dt(self, track_path, rep, dt):
        dt = random.choice([0.0100, 0.0200])
        event_files = sorted(   
            glob(
                str(
                    Path(os.path.split(track_path)[0].replace("tracks", "events"))
                    / f"{dt:.4f}"
                    / rep
                    / "*.h5"
                )
            )
        )
        return event_files, dt 
        

    def get_event_paths(self, track_path, rep, dt):
        
        event_files = sorted(
            glob(
                str(
                    Path(os.path.split(track_path)[0].replace("tracks", "events"))
                    / "events.h5"
                )
            )
        )
        return event_files, dt
    
    def make_track_iterator(self, dataloader):
        while True:
            for batch in dataloader:
                yield batch
    
    def env_is_wrapped(self, wrapper_class: Type[gym.Wrapper], indices: VecEnvIndices = None) -> List[bool]:
        """Check if worker environments are wrapped with a given wrapper"""
        return [False]*self.num_envs

    def env_method(
        self,
        method_name: str,
        *method_args,
        indices: VecEnvIndices = None,
        **method_kwargs
    ) -> List[Any]:
        """Call instance methods of vectorized environments."""
        raise NotImplementedError

    def get_attr(self, attr_name, indices=None):
        """
        Return attribute from vectorized environment.
        :param attr_name: (str) The name of the attribute whose value to return
        :param indices: (list,int) Indices of envs to get attribute from
        :return: (list) List of values of 'attr_name' in all environments
        """
        indices = self._get_indices(indices)
        return [getattr(self, attr_name) for _ in indices]
    
    def set_attr(self, attr_name, value, indices=None):
        """
        Set attribute inside vectorized environments.
        :param attr_name: (str) The name of attribute to assign new value
        :param value: (obj) Value to assign to `attr_name`
        :param indices: (list,int) Indices of envs to assign value
        :return: (NoneType)
        """
        raise NotImplementedError

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        observations, rewards, dones, infos = self.step(self.actions)
        return observations, rewards, dones, infos 


    def close(self):
        del self.envs
    
if __name__ == "__main__":
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = VecMF(data_dir=f'{_ROOT}/datasets/MultiTrack',
                extra_dir=f'{_ROOT}/datasets/MultiTrack',
                dt=0.01,
                patch_size=31,
                augment=True,
                n_train=30000,
                n_val=1000,
                track_name="shitomasi_custom_v5",
                representation='time_surfaces_v2_5',
                mixed_dt=False,
                force_shuffle=True,
                num_envs=8,
                mode='train',
                reward_config=hydra.utils.instantiate(
                    {
                        'align_reward': 1.0,
                        'keyframe_reward': 0.1,
                        'traj_length': 10,
                        'nr_points_for_align': 5,
                    }
                ),
                dataset='tartanair')
    env.reset()
    env.reset()
    env.reset()
