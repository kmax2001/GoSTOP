#!/usr/bin/env python3
import copy
import os
import numpy as np
import torch
import hydra
from datetime import datetime
from stable_baselines3.common.utils import get_linear_fn
from rl_algorithms.ppo import PPO
#from policies.attention_policy import CustomActorCriticPolicy

# THREAD_NUM = 1
# torch.set_num_threads(THREAD_NUM)
# os.environ ['OMP_NUM_THREADS'] = f'{THREAD_NUM}'
# os.environ ['MKL_NUM_THREADS'] = f'{THREAD_NUM}'
# os.environ ['NUMEXPR_NUM_THREADS'] = f'{THREAD_NUM}'
# os.environ ['OPENBLAS_NUM_THREADS'] = f'{THREAD_NUM}'
# os.environ ['VECLIB_MAXIMUM_THREADS'] = f'{THREAD_NUM}'


from omegaconf import OmegaConf, open_dict
from pytorch_lightning.strategies import DDPStrategy, DeepSpeedStrategy, SingleDeviceStrategy
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize, sync_envs_normalization
from stable_baselines3.common.callbacks import CallbackList
from config import CODE_ROOT
from util.cfg import propagate_keys
from util.logger import Logger
from util.callback import * #TODO 
import re
from policy.policies import get_blueprint, CustomActorCriticPolicy, CustomPrivilegedPolicy
from stable_baselines3.common.utils import set_random_seed


def configure_random_seed(seed, env=None):
    if env is not None:
        env.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_random_seed(seed)


@hydra.main(version_base="1.1", config_path='configs', config_name='train_defaults_rl')
def main(cfg):
    torch.init_num_threads()
    propagate_keys(cfg)
    run_name = f'{datetime.now().strftime("%Y%m%d-%H%M%S")}_{cfg.experiment}'
    if cfg.checkpoint_path.lower() != "none":
        run_name += '__' + os.path.basename(cfg.checkpoint_path).split('.')[0]

    model = hydra.utils.instantiate(
        cfg.model,
        _recursive_=False,
    ) 
    model = model.cuda()
    if cfg.checkpoint_path.lower() != "none":
        # Load weights        
        state_dict = torch.load(cfg.checkpoint_path, map_location="cuda:0")["state_dict"]
        if not hasattr(model, "joint_encoder"):
            # blinktrack renamed joint_encoder -> lstm_predictor; DT keeps joint_encoder
            state_dict = {k.replace("joint_encoder", "lstm_predictor"): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)   # TODO: tmp

    wandb_logger = Logger(run_name, project_name='ERK_Tracker',
                    no_logging= not cfg.wandb_logging,
                    last_steps=0, notes=cfg.logging_memo)
    model.wandb_logger = wandb_logger 
    eval_model = copy.deepcopy(model)   
    ## RL setup.
    policy_dict = get_blueprint(cfg.policy_model)
    policy_kwargs = policy_dict["policy_kwargs"]
    env = hydra.utils.instantiate(cfg.data, mode = "train", obs_dict = policy_dict, no_occ = cfg.no_occ)
    eval_env = hydra.utils.instantiate(cfg.data, mode="test", obs_dict = policy_dict)
    
    env = VecMonitor(env)
    env = VecNormalize(env, norm_obs= True, norm_reward = True, gamma=cfg.agent.gamma)
    eval_env = VecMonitor(eval_env)
    eval_env = VecNormalize(eval_env,norm_obs = True, training=False, norm_reward = False)



    # set random seed
    # configure_random_seed(1, env=env) #TODO


    # check if gou is available, if not use cpu
    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    # device ="cpu"
        #env.load_rms(cfg.policy_path[:-4] + '_rms.npz')
        #VecNormalize.load(path, env)
        #
        #val_env.load_rms(cfg.policy_path[:-4] + '_rms.npz')
    env.load_obs_encoder(model)
    eval_env.load_obs_encoder(eval_model)
    
    
    rl_model = PPO(
        tensorboard_log="./",
        policy=policy_dict["policy_class"],
        policy_kwargs=policy_kwargs,
        env=env,
        n_epochs=cfg.agent.n_epochs,
        gae_lambda=cfg.agent.gae_lambda,
        gamma=cfg.agent.gamma,
        n_steps=cfg.agent.n_steps,
        ent_coef=cfg.agent.ent_coef,
        vf_coef=cfg.agent.vf_coef,
        max_grad_norm=cfg.agent.max_grad_norm,
        batch_size=cfg.agent.batch_size,
        learning_rate=get_linear_fn(cfg.learning_rate, cfg.learning_rate*0.1, 1.0),
        clip_range=0.2,
        use_sde=cfg.agent.use_sde,
        verbose=1,
        # seed=cfg.seed,
        device=device,
        log_name= cfg.experiment
    )
    reset = True
    # Load policy
    init_timestep = 0 
    if cfg.policy_path.lower() != "none":
        policy_path = cfg.policy_path if os.path.isabs(cfg.policy_path) else os.path.join(CODE_ROOT, cfg.policy_path)
        env = VecNormalize.load(policy_path.replace("model.zip", "rms.pkl"), env)
        rl_model.load(policy_path, env=env)
        match = re.search(r'_(\d+)_model', policy_path)
        extracted_steps = int(match.group(1)) if match else 0
        rl_model.num_timesteps = extracted_steps
        rl_model._num_timesteps_at_start = extracted_steps
        resume = True
        init_timestep = extracted_steps
        
    callback = CallbackList([
        VisCallBack(out_dir = f"{CODE_ROOT}/debugging/{wandb_logger.name}/", vis_every = cfg.vis_every, init_step=init_timestep),
        SaveCallBack(run_name=run_name, save_every = cfg.save_every, init_step=init_timestep),
        EpisodeLogCallback(log_every=cfg.log_every*cfg.agent.n_steps*env.num_envs, init_step=init_timestep),
        # DirectEvalCallback(eval_env, best_model_save_path="./best_model", eval_freq = 500//cfg.data.num_envs, n_eval_episodes=5, deterministic=True, out_dir=f"{CODE_ROOT}/debugging/{wandb_logger.name}/")
    ])

    rl_model.learn(
        total_timesteps=int(cfg.total_timesteps),
        log_interval=cfg.log_every,
        callback=callback, 
        reset_num_timesteps=False
        
    )
    rl_model.save(f"{run_name}_model")


    stats_path = f"{run_name}_obs_rms.npz"
    np.savez(stats_path, mean=env.obs_rms.mean, var=env.obs_rms.var)


if __name__ == "__main__":
    main()
