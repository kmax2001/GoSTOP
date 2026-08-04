from importlib.metadata import distribution
import os
import cv2
import torch
import numpy as np

from config import CODE_ROOT
from glob import glob
from pathlib import Path

from util.data import (
    array_to_tensor,
    extract_glimpse,
    get_patch_voxel,
    read_input,
    get_patch_voxel_from_raw,
)
from loader.loader_eds import SequenceDataset
from util.vis import time_surface_to_rgb
from util.running_mean_std import RunningMeanStd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import (
    VecEnv,
    VecEnvIndices,
    VecEnvObs,
    VecEnvStepReturn,
)
from typing import Type, List, Any
from util.data import TrackObserver, get_gt_corners
import tqdm 
import time
from loader.loader_defaults_rl import CustomVecEnv
from scipy.interpolate import interp1d

class ECSubseq(SequenceDataset):
    # ToDO: Add to config file
    pose_r = 4
    pose_mode = False

    def __init__(
        self,
        root_dir,
        sequence_name,
        n_frames,
        patch_size,
        representation,
        dt,
        corner_config,
        image_folder="images_corrected",
        event_folder="events",
        transform_p="",
        **kwargs,
    ):
        super().__init__()

        # Store config
        self.root_dir = Path(root_dir)
        self.sequence_name = sequence_name
        self.patch_size = patch_size
        self.representation = representation
        self.dt, self.dt_us = dt, dt * 1e6
        self.sequence_dir = self.root_dir / self.sequence_name
        self.corner_config = corner_config
        self.image_folder = image_folder
        self.event_folder = event_folder
        self.device = torch.device("cuda")

        # Determine number of frames
        self.frame_dir = self.sequence_dir / self.image_folder
        # max_frames = len(list(self.frame_dir.iterdir()))
        max_frames = len(glob(str(self.frame_dir / "*.png")))
        if n_frames == -1 or n_frames > max_frames:
            self.n_frames = max_frames
        else:
            self.n_frames = n_frames

        # Check that event representations have been generated for this dt
        if not self.pose_mode:
            self.dir_representation = (
                self.root_dir
                / sequence_name
                / self.event_folder
                # / f"{dt:.4f}"
                # / f"{self.representation}"
            )
        else:
            self.dir_representation = (
                self.root_dir
                / sequence_name
                / self.event_folder
                / f"pose_{self.pose_r:.0f}"
                / f"{self.representation}"
            )

        if not self.dir_representation.exists():
            print(
                f"{self.representation} has not yet been generated for a dt of {self.dt}"
            )
            exit()

        # Read timestamps
        self.frame_ts_arr = np.genfromtxt(str(self.sequence_dir / f"images{transform_p}.txt"))
        # self.event_files = sorted(
        #     glob(
        #         str(
        #             self.dir_representation
        #             / "*.h5"
        #         )
        #     )
        # )

        # Read poses and camera matrix
        # if (self.sequence_dir / "colmap").exists():
        #     pose_data_path = self.sequence_dir / "colmap" / "stamped_groundtruth.txt"
        #     self.pose_data = np.genfromtxt(str(pose_data_path), skip_header=1)
        # else:
        #     self.pose_data = np.genfromtxt(str(self.sequence_dir / "groundtruth.txt"))
        # intrinsics = np.genfromtxt(str(self.sequence_dir / "calib.txt"))
        # self.camera_matrix = np.array(
        #     [
        #         [intrinsics[0], 0, intrinsics[2]],
        #         [0, intrinsics[1], intrinsics[3]],
        #         [0, 0, 1],
        #     ]
        # )

        # Tensor Manipulation
        if "v2" in self.representation:
            self.channels_in_per_patch = int(self.representation[-1])
            self.channels_in_per_patch *= 2
        elif "event_stack" in self.representation or "voxel_grid" in self.representation:
            self.channels_in_per_patch = 10
        self.cropping_fn = get_patch_voxel

        # Timing and Indices
        self.t_init = self.frame_ts_arr[0] #15.202934
        self.t_end = self.frame_ts_arr[-1] #18.888164
        #self.t_init = 15.208592
        #self.t_end = 18.888164
        self.t_now = self.t_init

        # Get counts
        self.n_events = int(np.ceil((self.t_end - self.t_init) / self.dt))
        self.n_tracks = None
        # Get first imgs
        self.first_image_path = self.get_frame_path(self.first_frame_idx)
        
        # self.event_first = array_to_tensor(read_input(str(self.dir_representation / '0000000.h5'), self.representation))
        self.gt_path = f'{CODE_ROOT}/datasets/gt_tracks/{sequence_name}{transform_p}.gt.txt'
        track_data = np.genfromtxt(self.gt_path)
        self.interp_gt_x, self.interp_gt_y = {}, {}
        for idx in np.unique(track_data[:,0]):
            curr_track_data = track_data[track_data[:,0] == idx][:,1:]
            self.interp_gt_x[idx] = interp1d(curr_track_data[:,0], curr_track_data[:,1])
            self.interp_gt_y[idx] = interp1d(curr_track_data[:,0], curr_track_data[:,2])

        # Extract keypoints, store reference patches
        self.initialize()
        self.event_path = os.path.join(self.dir_representation, "events.h5")
        raw_event = read_input(self.event_path, "raw")
        try:
            self.data_x = raw_event["x"][:]
            self.data_y = raw_event["y"][:]
            self.data_t = raw_event["t"][:]
            self.data_p = raw_event["p"][:]
            self.idx_mapping = raw_event["ms_to_idx"][:]
        finally:
            raw_event.close()
        self.event_t = self.data_t[0] * 1e-6

        

    def __len__(self):
        return
    

    def prepare_list(self):
        self.current_stack = np.zeros(self.n_tracks, dtype=np.int64)
    
    def partial_reset(self, mask):
        for i in range(self.n_tracks):
            if mask[i] == True:
                self.current_stack[i] = 0

    def override_eventframe(self, img_frame_idx):
        pass

    def reset(self):
        self.t_now = self.t_init
        self.event_t = self.data_t[0] * 1e-6
        self.u_centers = self.u_centers_init

    def initialize_reference_patches(self):
        # Store reference patches
        ref_input = (
            torch.from_numpy(self.frame_first.astype(np.float32) / 255)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        ref_input = ref_input.to(self.device)
        self.x_ref, self.x_ref_2 = self.get_patches(ref_input)

    def globals(self):
        for i in range(self.first_event_idx + 1, self.first_event_idx + self.n_events):
            self.t_now += self.dt
            x = array_to_tensor(
                read_input(
                    self.dir_representation / f"{str(int(i * self.dt_us)).zfill(7)}.h5",
                    self.representation,
                )
            )

            yield self.t_now, x.unsqueeze(0)

    def events(self):
        if self.pose_mode:
            self.event_representation_paths = sorted(
                glob(str(self.dir_representation / "*.h5")),
                key=lambda k: int(os.path.split(k)[1].replace(".h5", "")),
            )
            self.n_events = len(self.event_representation_paths)
            i_start = 0
        else:
            i_start = self.first_event_idx + 1

        for i in range(i_start, self.first_event_idx + self.n_events):
            # Get patch inputs and set current time
            if not self.pose_mode:
                self.t_now += self.dt
                if not os.path.exists(str(self.dir_representation / f"{str(int(i * self.dt_us)).zfill(7)}.h5")):
                    print('===========================================')
                    print(f'{str(self.dir_representation / f"{str(int(i * self.dt_us)).zfill(7)}.h5")} not exist')
                    print('not enough event! quit!')
                    print('===========================================')
                    break
                input_1 = read_input(
                    self.dir_representation / f"{str(int(i * self.dt_us)).zfill(7)}.h5",
                    self.representation,
                )
            else:
                self.t_now = (
                    float(
                        os.path.split(self.event_representation_paths[i])[1].replace(
                            ".h5", ""
                        )
                    )
                    * 1e-6
                )
                input_1 = read_input(
                    self.event_representation_paths[i], self.representation
                )

                if i > 0 and i % self.pose_r == 0:
                    # print(self.frame_dir / ('frame_' + f'{i // self.pose_r}'.zfill(8) + '.png'))
                    ref_input = cv2.imread(
                        str(
                            self.frame_dir
                            / ("frame_" + f"{i//self.pose_r}".zfill(8) + ".png")
                        ),
                        cv2.IMREAD_GRAYSCALE,
                    )
                    ref_input = (
                        torch.from_numpy(ref_input.astype(np.float32) / 255.0)
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .to(self.x_ref.device)
                    )
                    self.x_ref = extract_glimpse(
                        ref_input.repeat(self.u_centers.size(0), 1, 1, 1),
                        (self.patch_size, self.patch_size),
                        self.u_centers.detach() + 0.5,
                        mode="bilinear",
                    )

            input_1 = np.array(input_1)
            input_1 = np.transpose(input_1, (2, 0, 1))
            input_1 = torch.from_numpy(input_1).unsqueeze(0).to(self.u_centers.device)
            x = extract_glimpse(
                input_1.repeat(self.u_centers.size(0), 1, 1, 1),
                (self.patch_size, self.patch_size),
                self.u_centers.detach() + 0.5,
            )
            x = torch.cat([x, self.x_ref], dim=1)

            yield self.t_now, x

    def events_2(self, use_tqdm = False):
        logging_width = 140
        self.dones = np.zeros(self.n_tracks, dtype=np.bool)
        if self.pose_mode:
            self.event_representation_paths = sorted(
                glob(str(self.dir_representation / "*.h5")),
                key=lambda k: int(os.path.split(k)[1].replace(".h5", "")),
            )
            i_start = 0
        else:
            i_start = self.first_event_idx+1
        event_range = range(i_start, self.first_event_idx + self.n_events)
        if use_tqdm:
            event_range = tqdm.tqdm(
            event_range,
            total=self.n_events,
            desc="Event stream",
            leave=True,
        )
        for i in event_range:
            vis = np.zeros((self.patch_size*2*self.n_tracks, self.patch_size*2+ logging_width, 3))

            # Get patch inputs and set current time
            infos = {}
            if not self.pose_mode:
                self.t_now += self.dt
                self.event_t += self.dt
                x = torch.zeros(
                    (self.n_tracks, self.channels_in_per_patch, self.patch_size, self.patch_size),
                    device=self.u_centers.device,
                )
                xx = torch.zeros(
                    (self.n_tracks, self.channels_in_per_patch, self.patch_size * 2, self.patch_size * 2),
                    device=self.u_centers.device,
                )
                max_ms = len(self.idx_mapping) - 1
                for track_idx, center in enumerate(self.u_centers):
                    self.current_stack[track_idx] += 1
                    start_ms = int(self.dt * (i - self.current_stack[track_idx]) * 1000)
                    end_ms = int(self.dt * i * 1000)
                    start_ms = min(max(start_ms, 0), max_ms)
                    end_ms = min(max(end_ms, 0), max_ms)
                    start_ind = self.idx_mapping[start_ms]
                    end_ind = self.idx_mapping[end_ms]

                    center_np = center.detach().cpu().numpy()
                    x[track_idx] = get_patch_voxel_from_raw(
                        self.data_x[start_ind:end_ind],
                        self.data_y[start_ind:end_ind],
                        self.data_p[start_ind:end_ind],
                        self.data_t[start_ind:end_ind],
                        center_np,
                        self.patch_size,
                        (260, 346, self.channels_in_per_patch),
                    ).to(self.u_centers.device)
                    xx[track_idx] = get_patch_voxel_from_raw(
                        self.data_x[start_ind:end_ind],
                        self.data_y[start_ind:end_ind],
                        self.data_p[start_ind:end_ind],
                        self.data_t[start_ind:end_ind],
                        center_np,
                        self.patch_size * 2,
                        (260, 346, self.channels_in_per_patch),
                    ).to(self.u_centers.device)

            else:
                self.t_now = (
                    float(
                        os.path.split(self.event_representation_paths[i])[1].replace(
                            ".h5", ""
                        )
                    )
                    * 1e-6
                )
                input_1 = read_input(
                    self.event_representation_paths[i], self.representation
                )

                if i > 0 and i % self.pose_r == 0:
                    # print(self.frame_dir / ('frame_' + f'{i // self.pose_r}'.zfill(8) + '.png'))
                    ref_input = cv2.imread(
                        str(
                            self.frame_dir
                            / ("frame_" + f"{i//self.pose_r}".zfill(8) + ".png")
                        ),
                        cv2.IMREAD_GRAYSCALE,
                    )
                    ref_input = (
                        torch.from_numpy(ref_input.astype(np.float32) / 255.0)
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .to(self.x_ref.device)
                    )
                    self.x_ref = extract_glimpse(
                        ref_input.repeat(self.u_centers.size(0), 1, 1, 1),
                        (self.patch_size, self.patch_size),
                        self.u_centers.detach() + 0.5,
                        mode="bilinear",
                    )
                input_1 = np.array(input_1)
                input_1 = np.transpose(input_1, (2, 0, 1))
                input_1 = torch.from_numpy(input_1).unsqueeze(0).to(self.u_centers.device)
                x = extract_glimpse(
                    input_1.repeat(self.u_centers.size(0), 1, 1, 1),
                    (self.patch_size, self.patch_size),
                    self.u_centers.detach() + 0.5,
                )
                xx = extract_glimpse(
                    input_1.repeat(self.u_centers.size(0), 1, 1, 1),
                    (self.patch_size * 2, self.patch_size * 2),
                    self.u_centers.detach() + 0.5,
                )
            
            for i in range(self.n_tracks):
                img_tmp = time_surface_to_rgb(xx[i].cpu().numpy().copy())
                log_tmp = np.zeros((self.patch_size*2, logging_width, 3))
                cv2.putText(log_tmp, f"n = {int(self.current_stack[i])}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
                try:
                    cur_gt = np.array([self.interp_gt_x[i](self.t_now-self.dt), self.interp_gt_y[i](self.t_now-self.dt)])
                    error = f"{np.linalg.norm(cur_gt- self.u_centers[i].cpu().numpy()):.3f}"
                except:
                    self.dones[i] = True
                    error = "-"
                cv2.putText(log_tmp, f"e = {error}", (2, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
                vis[self.patch_size*2*(i): self.patch_size*2*(i+1), :-logging_width] = img_tmp
                vis[self.patch_size*2*(i): self.patch_size*2*(i+1), -logging_width:] = log_tmp
        
            x = torch.cat([x, self.x_ref], dim=1)
            xx = torch.cat([xx, self.x_ref_2], dim=1)

            self.x = x.clone()
            self.xx = xx.clone()
        

            yield self.t_now, x, xx, vis 
    

    def full_representation_events(self):
        self.event_representation_paths = sorted(
            glob(str(self.dir_representation / "*.h5")),
            key=lambda k: int(os.path.split(k)[1].replace(".h5", "")),
        )
        self.n_events = len(self.event_representation_paths)
        i_start = 0

        for i in range(i_start, self.n_events):
            self.t_now = (
                float(
                    os.path.split(self.event_representation_paths[i])[1].replace(
                        ".h5", ""
                    )
                )
                * 1e-6
            )
            events_repr = read_input(
                self.event_representation_paths[i], self.representation
            )

            events_repr = np.array(events_repr)
            events_repr = np.transpose(events_repr, (2, 0, 1))

            yield self.t_now, events_repr

    def frames(self):
        for i in range(self.first_frame_idx, self.first_frame_idx + self.n_frames):
            # Update time info
            # self.t_now = self.frame_ts_arr[i]

            # frame = cv2.imread(
            #     self.get_frame_path(i),
            #     cv2.IMREAD_GRAYSCALE,
            # )
            # yield self.t_now, frame
            yield self.get_frame(i)

    def get_next(self):
        pass

    def check_next_rgb_time(self, next_rgb_idx):
        if next_rgb_idx >= self.first_frame_idx + self.n_frames:
            return False

        next_rgb_t = self.frame_ts_arr[next_rgb_idx]
        return self.t_now + self.dt > next_rgb_t

    def get_frame(self, image_idx, grayscale=False):   
        # Update time info
        # self.t_now = self.frame_ts_arr[idx]

        frame = cv2.imread(
            self.get_frame_path(image_idx),
            cv2.IMREAD_GRAYSCALE,
        )
        return self.frame_ts_arr[image_idx], frame
    
    def get_frame_path(self, image_idx):
        return str(
                    self.sequence_dir
                    / self.image_folder
                    / ("frame_" + f"{image_idx}".zfill(8) + ".png")
                )

class ECSubseq_Venv(CustomVecEnv):
    def __init__(self,
            root_dir,
            sequence_name,
            n_frames,
            patch_size,
            representation,
            dt,
            corner_config,
            image_folder="images_corrected",
            event_folder="events",
            transform_p="", obs_dict = None, num_envs = 3,
            **kwargs,):
    
        self.num_envs = num_envs
        super().__init__(obs_dict)
        self.obs_dim = self.agent_obs_dim
        self.action_space = spaces.Discrete(2)
        self.obs_rms = RunningMeanStd(shape= (self.agent_obs_dim, ))
        
        self.batch_size = self.num_envs
        self.dt = dt
        self.representation = representation
        self.patch_size = patch_size
        self.max_ts = 5
        self.envs = ECSubseq(root_dir, sequence_name, n_frames, patch_size, representation, dt, corner_config, image_folder, event_folder, transform_p)
        self.model = None
        self.generator = None
        self.vis_arr = []
        self.y_pred_buffer = None





    def reset(self):
        self.obs_encoder.reset(self.num_envs)
        self.tracks_pred = TrackObserver(
            t_init=self.envs.t_init, u_centers_init=self.envs.u_centers.cpu()
        )
        self.generator = self.envs.events_2(use_tqdm=True)
        self.y_pred_buffer = torch.zeros((self.envs.n_tracks, 2), device= self.obs_encoder.device)

        infos = []
        ## about s
        for idx in range(self.envs.n_tracks):
            info = {}    
            info["stacked_length"] = int(self.envs.current_stack[idx])
            info["vis"] = np.array(1.0).reshape(1, -1 )
            info["left_norm"] = np.zeros((1,1))
            info["y"] = np.zeros((1,2))
            info["gt_movement"] = np.zeros((1,2))
            infos.append(info)
        t, x, xx, vis = next(self.generator)
        self.obs_encoder.register_ref(self.envs.x_ref, self.envs.x_ref_2)
        for idx in range(self.envs.n_tracks):
            infos[idx]["cur_ts"] = self.envs.xx[idx]
        
        ## about s' 
        for idx in range(self.envs.n_tracks):
            infos[idx]["stacked_length_obs"] = int(self.envs.current_stack[idx])

        x = x.cuda()
        xx = xx.cuda()
        observations = self.current_observe_fn(x, xx, infos, np.zeros(self.num_envs))
        return observations
    
    def vis_value(self, values, probs = None):
        logging_width  = 140
        patch_height = self.envs.patch_size * 2
        for i in range(self.envs.n_tracks):
            y_offset = i * patch_height
            x_offset = self.vis_arr[-1].shape[1] - logging_width
            v_text = f"V= {values[i]:.3f}"
            cv2.putText(self.vis_arr[-1], v_text, (x_offset+2, y_offset+46), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,255), 1)
            if probs is not None:
                prob_0 = probs[i][0].cpu().numpy()
                prob_1 = probs[i][1].cpu().numpy()
                prob_text = f"P= {prob_0:.2f}, {prob_1:.2f}"
                cv2.putText(self.vis_arr[-1], prob_text, (x_offset+72, y_offset+14), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,255), 1)


    def step(self, action, **kwargs):
        
        time1 = time.time()

        infos = []
        for idx in range(self.envs.n_tracks):
            info = {}
            info["stacked_length"] = int(self.envs.current_stack[idx])
            info["vis"] = np.array(1.0).reshape(1, -1 )
            info["left_norm"] = np.zeros((1,1))
            info["y"] = np.zeros((1,2))
            info["gt_movement"] = np.zeros((1,2))
            infos.append(info)

        with torch.inference_mode():
            time2 = time.time()
            if action.sum():
                active_idx_np = np.flatnonzero(action == 1)
                active_idx_t = torch.as_tensor(active_idx_np, device= self.obs_encoder.device, dtype= torch.long)
                # import pdb; pdb.set_trace()
                self.y_pred_buffer[active_idx_t]= self.obs_encoder(self.envs.x[active_idx_t], self.envs.xx[active_idx_t], update = torch.from_numpy(action).to(self.obs_encoder.device))[0][:,:2]
        self.envs.accumulate_y_hat(self.y_pred_buffer * torch.from_numpy(action.reshape(-1,1)).to(self.obs_encoder.device))
        self.tracks_pred.add_observation(self.envs.t_now, self.envs.u_centers.cpu().numpy(), mask= action==1)
        self.envs.partial_reset(action)
        
        ## observe 
        t, x, xx, vis = next(self.generator)
        self.vis_arr.append(vis)

        ## about s' 
        for idx in range(self.envs.n_tracks):
            infos[idx]["stacked_length_obs"] = int(self.envs.current_stack[idx])
            infos[idx]["cur_ts"] = self.envs.xx[idx]
            
        #reward = self.compute_reward()
        with torch.inference_mode():
            observations = self.current_observe_fn(x, xx, infos, action)
        reward = np.zeros(self.num_envs,)
        dones = self.envs.dones
        for idx in range(self.envs.n_tracks):
            infos[idx]["time_metric"] = {}

        return observations, reward, dones, infos
            
    
    def compute_reward(self):
        pass 
        
    def load_obs_encoder(self, model):
        self.obs_encoder = model
        for p in self.obs_encoder.parameters():
            p.requires_grad = False
        self.obs_encoder.eval()
    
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
