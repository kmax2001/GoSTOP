from stable_baselines3.common.vec_env.base_vec_env import (
    VecEnv,
    VecEnvIndices,
    VecEnvObs,
    VecEnvStepReturn,
)
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch

class CustomVecEnv(VecEnv):
    
    def __init__(self, obs_dict= None):    
        self.return_observation_only = obs_dict.get(
            "return_observation_only",
            "forinfer" in self.__class__.__module__,
        )
        if obs_dict["obs_type"] == "Box":
            self.obs_shape = obs_dict["obs_shape"]
            self.observation_space = spaces.Box(
                low=-np.inf, 
                high=np.inf, 
                shape=self.obs_shape, 
                dtype=np.float32
            )
            self.agent_obs_dim = self.obs_shape[0]

        elif obs_dict["obs_type"] == "Dict":
            spec = obs_dict["obs_dict_spec"]
            self.observation_space = spaces.Dict({
                key : spaces.Box(low=-np.inf, high=np.inf, shape=spec[key], dtype=np.float32) for key, value in spec.items()
            })
            self.prev_vector = np.zeros([self.num_envs] + list(spec["vector"]))
            self.agent_obs_dim = spec["vector"][0]
        self._observe_methods = {
            "last_inf": self._observe_last_inf,
            "prev_last_inf_cur_emb": self._observe_two,
            "cur_emb_stacked_length": self._observe_cur_stacked,
            "raw_input_stacked_length": self._observe_raw_input_stacked,
            "raw_input_stacked_length_infer": self._observe_raw_input_stacked,
            "cur_emb_stacked_length_priv": self._observe_cur_stacked_priv,
            "raw_input_stacked_length_priv": self._observe_raw_input_stacked_priv,
            "raw_input_stacked_length_priv_infer": self._observe_raw_input_stacked_priv,
            "raw_input_stacked_priv_w_gt": self._observe_raw_input_stacked_priv_w_gt,
            "raw_input_stacked_length_priv_wo_time": self._observe_raw_input_stacked_priv_wo_time,
            "raw_input_stacked_length_priv_wo_gt": self._observe_raw_input_stacked_priv_wo_gt,
            "raw_input_stacked_length_priv_small_patch": self._observe_raw_input_stacked_priv_small_patch
        }
        self.obs_encoder = None
        self.current_observe_fn = self._wrap_observe_fn(self._observe_methods[obs_dict["obs_method"]])

    def _wrap_observe_fn(self, observe_fn):
        def wrapped_observe_fn(*args, **kwargs):
            result = observe_fn(*args, **kwargs)
            if self.return_observation_only:
                if isinstance(result, tuple):
                    return result[1]
                return result
            if isinstance(result, tuple):
                return result
            return None, result
        return wrapped_observe_fn

    def _observe_last_inf(self, x, xx, infos, action = None):
        y_pred, observations = self.obs_encoder(x, xx, update = torch.from_numpy(action).to(xx.device))
        observations = observations.cpu().numpy()
        return y_pred, observations
    
    def _observe_two(self, x, xx, infos, action = None):
        res = self.obs_encoder.obs_embedding_f0_squ(xx, update = torch.from_numpy(action).to(xx.device))
        y_pred = res[0]
        observations = {"feature_map": res[1].cpu().numpy(), "vector": self.prev_vector.copy()}
        self.prev_vector = res[2].cpu().numpy()
        return y_pred, observations

    def _observe_cur_stacked(self, x, xx, infos, action = None):
        res = self.obs_encoder.obs_embedding_f0_squ(xx, update = torch.from_numpy(action).to(xx.device))
        y_pred = res[0]
        stacked_length= np.array([info["stacked_length_obs"] for idx, info in enumerate(infos)])
        observations = {"feature_map": res[1].cpu().numpy(), "vector": stacked_length.reshape(-1,1)}
        return y_pred, observations 
    
    def _observe_raw_input_stacked(self, x, xx, infos, action = None):
        y_pred, _ = self.obs_encoder(x, xx, update = torch.from_numpy(action).to(xx.device))
        stacked_length= np.array([info["stacked_length_obs"] for idx, info in enumerate(infos)])
        observations = {"feature_map": xx.cpu().numpy()[:, :-1], "vector": stacked_length.reshape(-1,1)}
        return y_pred, observations 
    
    def _observe_raw_input_stacked(self, x, xx, infos, action = None):
        stacked_length= np.array([info["stacked_length_obs"] for idx, info in enumerate(infos)])
        observations = {"feature_map": xx.cpu().numpy()[:, :-1], "vector": stacked_length.reshape(-1,1)}
        return None, observations 
    
    def _observe_cur_stacked_priv(self, x, xx, infos, action = None):
        res = self.obs_encoder.obs_embedding_f0_squ(xx, update = torch.from_numpy(action).to(xx.device))
        y_pred = res[0]
        stacked_length= np.array([info["stacked_length_obs"] for idx, info in enumerate(infos)])
        priv = np.concatenate([np.concatenate([info["vis"], info["left_norm"], info["y"], info["gt_movement"]], axis=1) for info in infos], axis=0)
        observations = {"feature_map": res[1].cpu().numpy(), "vector": stacked_length.reshape(-1,1), "privileged_vector": priv}
        return y_pred, observations
    
    def _observe_raw_input_stacked_priv(self, x, xx, infos, action= None):
        y_pred = None
        if not self.return_observation_only:
            y_pred, _ = self.obs_encoder(x, xx, update = torch.from_numpy(action).to(xx.device))
        stacked_length= np.array([info["stacked_length_obs"] for idx, info in enumerate(infos)])
        priv = np.concatenate([np.concatenate([info["vis"], info["left_norm"], info["y"], info["gt_movement"]], axis=1) for info in infos], axis=0)
        observations = {"feature_map": xx.cpu().numpy()[:, :-1],  "vector": stacked_length.reshape(-1,1), "privileged_vector": priv}
        return y_pred, observations
    
    def _observe_raw_input_stacked_priv_w_gt(self, x, xx, infos, action= None):
        y_pred = None
        if not self.return_observation_only:
            y_pred, _ = self.obs_encoder(x, xx, update = torch.from_numpy(action).to(xx.device))
        stacked_length= np.array([info["stacked_length_obs"] for idx, info in enumerate(infos)])
        priv = np.concatenate([np.concatenate([info["y"], info["gt_movement"]], axis=1) for info in infos], axis=0)
        observations = {"feature_map": xx.cpu().numpy()[:, :-1],  "vector": stacked_length.reshape(-1,1), "privileged_vector": priv}
        return y_pred, observations
    
    def _observe_raw_input_stacked_priv_wo_time(self, x, xx, infos, action= None):
        y_pred = None
        if not self.return_observation_only:
            y_pred, _ = self.obs_encoder(x, xx, update = torch.from_numpy(action).to(xx.device))
        stacked_length= np.array([info["stacked_length_obs"] for idx, info in enumerate(infos)])
        priv = np.concatenate([np.concatenate([info["vis"], info["y"], info["gt_movement"]], axis=1) for info in infos], axis=0)
        observations = {"feature_map": xx.cpu().numpy()[:, :-1],  "vector": stacked_length.reshape(-1,1), "privileged_vector": priv}
        return y_pred, observations

    def _observe_raw_input_stacked_priv_wo_gt(self, x, xx, infos, action= None):
        y_pred = None
        if not self.return_observation_only:
            y_pred, _ = self.obs_encoder(x, xx, update = torch.from_numpy(action).to(xx.device))
        stacked_length= np.array([info["stacked_length_obs"] for idx, info in enumerate(infos)])
        priv = np.concatenate([np.concatenate([info["left_norm"]], axis=1) for info in infos], axis=0)
        observations = {"feature_map": xx.cpu().numpy()[:, :-1],  "vector": stacked_length.reshape(-1,1), "privileged_vector": priv}
        return y_pred, observations
    
    def _observe_raw_input_stacked_priv_small_patch(self, x, xx, infos, action= None):
        y_pred = None
        if not self.return_observation_only:
            y_pred, _ = self.obs_encoder(x, xx, update = torch.from_numpy(action).to(xx.device))
        stacked_length= np.array([info["stacked_length_obs"] for idx, info in enumerate(infos)])
        priv = np.concatenate([np.concatenate([info["vis"], info["left_norm"], info["y"], info["gt_movement"]], axis=1) for info in infos], axis=0)
        observations = {"feature_map": x.cpu().numpy()[:, :-1],  "vector": stacked_length.reshape(-1,1), "privileged_vector": priv}
        return y_pred, observations