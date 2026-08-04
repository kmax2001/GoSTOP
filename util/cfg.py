from omegaconf import OmegaConf, open_dict


def propagate_keys(cfg, testing=False):
    OmegaConf.set_struct(cfg, True)
    with open_dict(cfg):
        cfg.data.representation = cfg.representation
        cfg.data.track_name = cfg.track_name
        cfg.data.patch_size = cfg.patch_size

        cfg.model.representation = cfg.representation
        cfg.model.patch_size = cfg.patch_size
        # cfg.model.d_max = cfg.d_max
        # cfg.data.d_max = cfg.d_max
        # cfg.data.n_sample = cfg.n_sample
        # cfg.model.radius = cfg.radius
        # cfg.data.radius = cfg.radius
        if OmegaConf.select(cfg, "reward_f") is not None:
            cfg.data.reward_f = cfg.reward_f

        if OmegaConf.select(cfg, "data.batch_size") is not None:
            cfg.model.batch_size = cfg.data.batch_size
        
        if OmegaConf.select(cfg, "agent.n_steps") is not None:
            cfg.data.n_steps = cfg.agent.n_steps
        
        if OmegaConf.select(cfg, "obs_dim") is not None:
            cfg.data.obs_dim = cfg.obs_dim
            
        if not testing:
            cfg.model.n_vis = cfg.n_vis
            cfg.model.init_unrolls = cfg.init_unrolls
            cfg.model.max_unrolls = cfg.max_unrolls
            cfg.model.debug = cfg.debug
            cfg.model.eval_freq = cfg.eval_freq
            cfg.model.kalman = cfg.kalman

        cfg.model.pose_mode = cfg.data.name == "pose"