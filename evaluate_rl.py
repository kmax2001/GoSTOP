import os
import torch

THREAD_NUM = 16
torch.set_num_threads(THREAD_NUM)
os.environ ['OMP_NUM_THREADS'] = f'{THREAD_NUM}'
os.environ ['MKL_NUM_THREADS'] = f'{THREAD_NUM}'
os.environ ['NUMEXPR_NUM_THREADS'] = f'{THREAD_NUM}'
os.environ ['OPENBLAS_NUM_THREADS'] = f'{THREAD_NUM}'
os.environ ['VECLIB_MAXIMUM_THREADS'] = f'{THREAD_NUM}'

import yaml
import hydra
import torch
import pytorch_lightning as pl

from datetime import datetime
from omegaconf import OmegaConf, open_dict

from config import CODE_ROOT
from util.cfg import propagate_keys
#from model.klt import KLTTracker
from util.Torch import count_parameters, load_weights
from src.evaluate_mf import evaluate_mf
from src.evaluate_ec import evaluate_ec_pl
from src.evaluate_eds import evaluate_eds_pl
from src.evaluate_for_vis import evaluate_for_vis_pl
from model.blinktrack_image import BlinkTrack_Image
from script.benchmark import benchmark, benchmark_pl
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize, sync_envs_normalization
from src.evaluate_eds import CornerConfig
from util.data import TrackObserver, get_gt_corners

from loader.loader_ec_rl import ECSubseq_Venv
from loader.loader_real_rl import Realseq_Venv
from loader.loader_eds_rl import EDSSubseq_Venv
from script.vis.vis_evaluate_result import make_video

import os
import cv2
import tqdm
import hydra
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from gymnasium import spaces
from stable_baselines3.common.utils import obs_as_tensor
from omegaconf import OmegaConf
from stable_baselines3 import PPO
from policy.policies import get_blueprint, CustomActorCriticPolicy
from src.evaluate_rl_policy import evaluate_policy

import time


@hydra.main(config_path='configs', config_name='eval_real_defaults_rl', version_base=None)
def main(cfg):
    
    #os.makedirs(cfg.eval_log)
    #save_config(config)
    
    OmegaConf.set_struct(cfg, True)
    with open_dict(cfg):
        cfg.model.representation = cfg.representation
    if cfg.eval_dataset == 'mf':
        propagate_keys(cfg, testing=True)
    event_model = None
    rgb_model = None

    result_path = None
    transform_p = cfg.transform_p
    seqs = None #

    
    evaluate_name_list = []
    evaluate_name_list.append(cfg.eval_dataset)
    evaluate_name_list.append(cfg.eval_name)
    # if cfg.use_event:
    #     evaluate_name_list.append(cfg.model.name)
    #     print(cfg.event_weights_path)
    # if cfg.use_rgb:
    #     evaluate_name_list.append(cfg.rgb_model)
    # if cfg.use_kalman:
    #     evaluate_name_list.append('kalman')
    
    evaluate_name_list.append(datetime.now().strftime("%Y%m%d-%H%M%S"))
    evaluate_name = ''
    for eval_name in evaluate_name_list:
        evaluate_name += eval_name + '_'
    evaluate_name = evaluate_name[:-1]

    os.system(f'mkdir -p {CODE_ROOT}/output/evaluate_result/{evaluate_name[:-16]}/{evaluate_name[-15:]}')
    if result_path:
        os.system(f'mkdir -p {CODE_ROOT}/{os.path.dirname(result_path)}')

    if seqs:
        DATASETS = seqs
    else:
        if cfg.eval_dataset == "ec":    
            DATASETS = [
                "shapes_translation_8_88",
                "shapes_rotation_165_245",
                "shapes_6dof_485_565",
                "boxes_translation_330_410",
                "boxes_rotation_198_278",
            ]
        elif cfg.eval_dataset =="real":
            DATASETS = ['Desk', 'Pinwheel1', 'Pinwheel2', 'Pinwheel3', 'Basketball1', \
              'Basketball2', 'RoboticArm1', 'RoboticArm2']
        elif cfg.eval_dataset == "eds":
            DATASETS = [
                "peanuts_light_160_386",
                "rocket_earth_light_338_438",
                "ziggy_in_the_arena_1350_1650",
                "peanuts_running_2360_2460",
            ]
    corner_config = CornerConfig(30, 0.3, 15, 0.15, False, 11)
    
    model = hydra.utils.instantiate(
        cfg.model,
        _recursive_=False,
    )
    if cfg.event_weights_path.lower() != "none":
        # Load weights
        state_dict = torch.load(cfg.event_weights_path, map_location="cuda:0")["state_dict"]
        if not hasattr(model, "joint_encoder"):
            # blinktrack renamed joint_encoder -> lstm_predictor; DT keeps joint_encoder
            state_dict = {k.replace("joint_encoder", "lstm_predictor"): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)   # TODO: tmp
        

        # ModelCls = hydra.utils.get_class(cfg.model._target_)
        # model = ModelCls.load_from_checkpoint(checkpoint_path=cfg.checkpoint_path, strict=False)

        # # Override stuff for fine-tuning
        # model.hparams.optimizer.lr = cfg.model.optimizer.lr
        # model.hparams.optimizer._target_ = cfg.model.optimizer._target_
        # model.debug = True
        # model.unrolls = cfg.init_unrolls
        # model.max_unrolls = cfg.max_unrolls
        # model.pose_mode = cfg.model.pose_mode
        # model.eval_freq = cfg.eval_freq
    model = model.cuda()
    model.eval()


    policy_dict = get_blueprint(cfg.policy_model)

    policy_path = cfg.policy_path
    if policy_path.lower() != "none" and not os.path.isabs(policy_path):
        policy_path = os.path.join(CODE_ROOT, policy_path)

    for seq_name in DATASETS:
    
        gt_features_path = f'{cfg.eval_dataset_path}/gt_tracks/{seq_name}{transform_p}.gt.txt'

        gt_start_corners = get_gt_corners(gt_features_path)

        if cfg.eval_dataset =="ec":
            env = ECSubseq_Venv(f'{cfg.eval_dataset_path}/ec_subseq', seq_name, -1, cfg.patch_size, cfg.representation, 
                                0.005, corner_config, image_folder=cfg.image_folder,
                                event_folder=cfg.event_folder, transform_p=transform_p, obs_dict=policy_dict, num_envs=len(gt_start_corners))
        elif cfg.eval_dataset == "real":
            env = Realseq_Venv(f'{cfg.eval_dataset_path}/DEFT', seq_name, -1, cfg.patch_size, cfg.representation,
                                0.005, corner_config, image_folder=cfg.image_folder,
                                event_folder=cfg.event_folder, transform_p=transform_p, obs_dict=policy_dict, num_envs=len(gt_start_corners))
        elif cfg.eval_dataset == "eds":
            env = EDSSubseq_Venv(f'{cfg.eval_dataset_path}/eds_subseq', seq_name, -1, cfg.patch_size, cfg.representation, 
                                0.002, corner_config, image_folder=cfg.image_folder,
                                event_folder=cfg.event_folder, transform_p=transform_p, obs_dict=policy_dict, num_envs=len(gt_start_corners))
        env.load_obs_encoder(model)
        env = VecMonitor(env)
        env = VecNormalize(env, norm_obs = True, norm_reward =False, training = False)
        env = VecNormalize.load(policy_path.replace("model.zip", "rms.pkl"), env)
        extracted_steps = 0

        # print(f"stacked_length mean: {env.obs_rms['vector'].mean}")
        env.envs.override_keypoints(gt_start_corners)
        env.envs.prepare_list()
        model.reset(env.envs.n_tracks)
        rl_model = PPO.load(policy_path, env = env, device= "cuda")
        policy = rl_model.policy
        policy.eval()
        tracks_pred, s_vis_norm = evaluate_policy(policy, env, -1, deterministic=True, render=False)
        #vis_callback_inst._on_rollout_end()
        make_video(env.vis_arr, f'{CODE_ROOT}/vis/{evaluate_name[:-16]}/{seq_name}_{evaluate_name[-15:]}{cfg.transform_p}_{extracted_steps}.mp4', fps=5)
        # make_video(np.expand_dims(s_vis_norm.reshape(len(s_vis_norm), -1, s_vis_norm.shape[-1]), axis=-1), 
        # f'{CODE_ROOT}/vis/{evaluate_name[:-16]}/{seq_name}_{evaluate_name[-15:]}{cfg.transform_p}_{extracted_steps}_saliency.mp4', fps=5, is_color=False)
        env.close()
        res = np.unique(tracks_pred.track_data[:,1])
        print(f"Duration of {seq_name} : {res[0]} ~ {res[-1]}")
        np.savetxt(
            f'{CODE_ROOT}/output/evaluate_result/{evaluate_name[:-16]}/{evaluate_name[-15:]}/{seq_name}.txt',
            tracks_pred.track_data,
            fmt=["%i", "%.9f", "%i", "%i"],
            delimiter=" ",
        )

    metric = benchmark_pl(evaluate_name, DATASETS, result_path = result_path, transform_p = transform_p, eval_dataset_path = cfg.eval_dataset_path)




if __name__ == '__main__':

    pl.seed_everything(1234)
    main()