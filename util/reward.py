import torch
import numpy as np

def naive_distance(y, y_hat, action, infos):
    reward_mask = [1.0 for idx, info in enumerate(infos)]
    if self.obs_encoder is None:
        raise ValueError("Observation encoder is not loaded.")
    loss = torch.norm(y-y_hat, dim=-1)
    loss = loss.cpu().detach().numpy()
    loss = loss * reward_mask 
    return -loss

def tracking_loss_for_stop_02(y, y_hat, action, infos, coeff = 0.2):
    reward_mask = [(action[idx]==1 or info["stacked_length"]>=50)*info["stacked_length"]*2 for idx, info in enumerate(infos)]
    patch_size = infos[0]["patch_size"]
    dist = (torch.norm(y-y_hat, dim=-1))/patch_size    
    reward =reward_mask* torch.clamp(0.6-dist, min=-1).cpu().numpy() - coeff*action 
    return reward