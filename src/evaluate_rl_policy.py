import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch as th
import gymnasium as gym
from stable_baselines3.common import type_aliases
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor, is_vecenv_wrapped


def evaluate_policy(
    model: "type_aliases.PolicyPredictor",
    env: gym.Env | VecEnv,
    n_eval_episodes: int = 10,
    deterministic: bool = True,
    render: bool = False,
    callback: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
    reward_threshold: float | None = None,
    return_episode_rewards: bool = False,
    warn: bool = True,
):
    """
    Runs the policy for ``n_eval_episodes`` episodes and outputs the average return
    per episode (sum of undiscounted rewards).
    If a vector env is passed in, this divides the episodes to evaluate onto the
    different elements of the vector env. This static division of work is done to
    remove bias. See https://github.com/DLR-RM/stable-baselines3/issues/402 for more
    details and discussion.

    .. note::
        If environment has not been wrapped with ``Monitor`` wrapper, reward and
        episode lengths are counted as it appears with ``env.step`` calls. If
        the environment contains wrappers that modify rewards or episode lengths
        (e.g. reward scaling, early episode reset), these will affect the evaluation
        results as well. You can avoid this by wrapping environment with ``Monitor``
        wrapper before anything else.

    :param model: The RL agent you want to evaluate. This can be any object
        that implements a ``predict`` method, such as an RL algorithm (``BaseAlgorithm``)
        or policy (``BasePolicy``).
    :param env: The gym environment or ``VecEnv`` environment.
    :param n_eval_episodes: Number of episode to evaluate the agent
    :param deterministic: Whether to use deterministic or stochastic actions
    :param render: Whether to render the environment or not
    :param callback: callback function to perform additional checks,
        called ``n_envs`` times after each step.
        Gets locals() and globals() passed as parameters.
        See https://github.com/DLR-RM/stable-baselines3/issues/1912 for more details.
    :param reward_threshold: Minimum expected reward per episode,
        this will raise an error if the performance is not met
    :param return_episode_rewards: If True, a list of rewards and episode lengths
        per episode will be returned instead of the mean.
    :param warn: If True (default), warns user about lack of a Monitor wrapper in the
        evaluation environment.
    :return: Mean return per episode (sum of rewards), std of reward per episode.
        Returns (list[float], list[int]) when ``return_episode_rewards`` is True, first
        list containing per-episode return and second containing per-episode lengths
        (in number of steps).
    """
    is_monitor_wrapped = False
    # Avoid circular import
    from stable_baselines3.common.monitor import Monitor

    if not isinstance(env, VecEnv):
        env = DummyVecEnv([lambda: env])  # type: ignore[list-item, return-value]

    is_monitor_wrapped = is_vecenv_wrapped(env, VecMonitor) or env.env_is_wrapped(Monitor)[0]

    if not is_monitor_wrapped and warn:
        warnings.warn(
            "Evaluation environment is not wrapped with a ``Monitor`` wrapper. "
            "This may result in reporting modified episode lengths and rewards, if other wrappers happen to modify these. "
            "Consider wrapping environment first with ``Monitor`` wrapper.",
            UserWarning,
        )

    n_envs = env.num_envs
    episode_rewards = []
    episode_lengths = []

    # Divides episodes among different sub environments in the vector as evenly as possible

    current_rewards = np.zeros(n_envs)
    current_lengths = np.zeros(n_envs, dtype="int")
    observations = env.reset()
    states = None
    episode_starts = np.ones((env.num_envs,), dtype=bool)
    step = 0
    action_cnt = 0
    state_cnt = 0

    saliency_vis_list = []

    i = 0
    while True:
        actions, states = model.predict(
            observations,  # type: ignore[arg-type]
            state=states,
            episode_start=episode_starts,
            deterministic=deterministic,
        )

        ######################333
        obs_tensor, _ = model.obs_to_tensor(observations)

        th.set_grad_enabled(True)

        model.zero_grad()
        current_obs = {k: v.detach().clone().requires_grad_(True) for k, v in obs_tensor.items()}
        features = model.extract_features(current_obs)
        values = model.value_net(model.mlp_extractor.value_net(features))

        # _, values, _ = model(current_obs)
        loss = values.mean()
        loss.backward()
        saliencies = {}
        for k, v in current_obs.items():
            if v.grad is not None:
                # print(f"Key {k} grad sum: {v.grad.abs().sum()}")
                grad_abs = v.grad.abs()
                if len(v.shape) == 4:
                    saliencies[k] = grad_abs.max(dim=1)[0].squeeze().detach().cpu().numpy()
                else:
                    saliencies[k] = grad_abs.squeeze().detach().cpu().numpy()
            else:
                saliencies[k] = None
        model.zero_grad()
        for v in current_obs.values():
            if v.grad is not None:
                v.grad.zero_()

        distribution = model.get_distribution(current_obs)
        actions_tensor = th.as_tensor(actions).to(model.device)
        log_prob = distribution.log_prob(actions_tensor)
        log_prob.mean().backward()

        policy_saliencies = {}
        for k, v in current_obs.items():
            if v.grad is not None:
                grad_abs = v.grad.abs()
                if len(v.shape) == 4:
                    policy_saliencies[k] = grad_abs.max(dim=1)[0].squeeze().detach().cpu().numpy()
                else:
                    policy_saliencies[k] = grad_abs.squeeze().detach().cpu().numpy()

        # saliency_vis_list.append(policy_saliencies["feature_map"])


        with torch.no_grad():
            values_np = values.detach().cpu().numpy().flatten()
            probs = distribution.distribution.probs
        th.set_grad_enabled(False)

        ##############################

        env.vis_value(values_np, probs)
        #import pdb; pdb.set_trace()
        #actions = np.ones_like(actions) * (step % 1 == 0)
        # actions[:] = 1
        try:
            new_observations, rewards, dones, infos = env.step(actions)
        except StopIteration:   # dataloader ran out of events -> sequence finished
            break
        # print(action_cnt, state_cnt)
        action_cnt+=actions[dones==False].sum()
        state_cnt +=(dones==False).sum()
        current_rewards += rewards
        current_lengths += 1
        observations = new_observations
        step +=1
        i += 1

    # s_vis = np.stack(saliency_vis_list, axis=0)  # (time, H, W)

    # view_min = s_vis.min(axis=(2,3), keepdims=True)
    # view_max = s_vis.max(axis=(2,3), keepdims=True)
    # eps = 1e-8
    # s_vis_norm = (s_vis - view_min) / (view_max - view_min + eps)
    # s_vis_norm = (s_vis_norm * 255).astype(np.uint8)

    print(f"action_cnt:{action_cnt}, state_cnt:{state_cnt}, stop_ratio:{action_cnt/state_cnt}")
    return env.tracks_pred, None #s_vis_norm


def evaluate_policy_infer(
    model: "type_aliases.PolicyPredictor",
    env: gym.Env | VecEnv,
    n_eval_episodes: int = 10,
    deterministic: bool = True,
    render: bool = False,
    callback: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
    reward_threshold: float | None = None,
    return_episode_rewards: bool = False,
    warn: bool = True,
):
    """
    Runs the policy for ``n_eval_episodes`` episodes and outputs the average return
    per episode (sum of undiscounted rewards).
    If a vector env is passed in, this divides the episodes to evaluate onto the
    different elements of the vector env. This static division of work is done to
    remove bias. See https://github.com/DLR-RM/stable-baselines3/issues/402 for more
    details and discussion.

    .. note::
        If environment has not been wrapped with ``Monitor`` wrapper, reward and
        episode lengths are counted as it appears with ``env.step`` calls. If
        the environment contains wrappers that modify rewards or episode lengths
        (e.g. reward scaling, early episode reset), these will affect the evaluation
        results as well. You can avoid this by wrapping environment with ``Monitor``
        wrapper before anything else.

    :param model: The RL agent you want to evaluate. This can be any object
        that implements a ``predict`` method, such as an RL algorithm (``BaseAlgorithm``)
        or policy (``BasePolicy``).
    :param env: The gym environment or ``VecEnv`` environment.
    :param n_eval_episodes: Number of episode to evaluate the agent
    :param deterministic: Whether to use deterministic or stochastic actions
    :param render: Whether to render the environment or not
    :param callback: callback function to perform additional checks,
        called ``n_envs`` times after each step.
        Gets locals() and globals() passed as parameters.
        See https://github.com/DLR-RM/stable-baselines3/issues/1912 for more details.
    :param reward_threshold: Minimum expected reward per episode,
        this will raise an error if the performance is not met
    :param return_episode_rewards: If True, a list of rewards and episode lengths
        per episode will be returned instead of the mean.
    :param warn: If True (default), warns user about lack of a Monitor wrapper in the
        evaluation environment.
    :return: Mean return per episode (sum of rewards), std of reward per episode.
        Returns (list[float], list[int]) when ``return_episode_rewards`` is True, first
        list containing per-episode return and second containing per-episode lengths
        (in number of steps).
    """
    is_monitor_wrapped = False
    # Avoid circular import
    from stable_baselines3.common.monitor import Monitor

    if not isinstance(env, VecEnv):
        env = DummyVecEnv([lambda: env])  # type: ignore[list-item, return-value]

    is_monitor_wrapped = is_vecenv_wrapped(env, VecMonitor) or env.env_is_wrapped(Monitor)[0]

    if not is_monitor_wrapped and warn:
        warnings.warn(
            "Evaluation environment is not wrapped with a ``Monitor`` wrapper. "
            "This may result in reporting modified episode lengths and rewards, if other wrappers happen to modify these. "
            "Consider wrapping environment first with ``Monitor`` wrapper.",
            UserWarning,
        )

    n_envs = env.num_envs
    episode_rewards = []
    episode_lengths = []

    # Divides episodes among different sub environments in the vector as evenly as possible

    current_rewards = np.zeros(n_envs)
    current_lengths = np.zeros(n_envs, dtype="int")
    observations = env.reset()
    states = None
    episode_starts = np.ones((env.num_envs,), dtype=bool)
    step = 0
    action_cnt = 0
    state_cnt = 0

    runtime_list = []
    steptime_list = []
    time_dict = None

    total_start = time.time()
    i = 0
    while True:
        if th.cuda.is_available():
            th.cuda.synchronize()
        start = time.time()
        with torch.inference_mode():
            actions, states = model.predict(
                observations,  # type: ignore[arg-type]
                state=states,
                episode_start=episode_starts,
                deterministic=deterministic,
            )

        if th.cuda.is_available():
            th.cuda.synchronize()
        end = time.time()
        runtime_list.append(end-start)
        ######################333
        start = time.time()
        # actions[:] = 1
        try:
            new_observations, rewards, dones, infos = env.step(actions)
        except StopIteration:   # dataloader ran out of events -> sequence finished
            break

        end = time.time()
        if time_dict is None:
            time_dict = {k: [] for k in infos[0]["time_metric"].keys()}
        for k, v in infos[0]["time_metric"].items():
            time_dict[k].append(v)
        steptime_list.append(end-start)
        action_cnt+=actions[dones==False].sum()
        state_cnt +=(dones==False).sum()
        current_rewards += rewards
        current_lengths += 1
        observations = new_observations
        step +=1
        i += 1

    # print(f"total_elapsed: {(time.time()-total_start):.6f}")
    # print(f"action_cnt:{action_cnt}, state_cnt:{state_cnt}, stop_ratio:{action_cnt/state_cnt}")
    # print(f"run_time: {sum(runtime_list)/len(runtime_list):.6f}, {sum(runtime_list):.2f} all")
    # print(f"step_time: {sum(steptime_list)/len(steptime_list):.6f}, {sum(steptime_list):.2f} all")
    # print(f"n_tracks_number: {env.envs.n_tracks}")
    for k, v in time_dict.items():
        print(f"{k}: {sum(v)/len(v):.5f}, {sum(v):.2f} all")

    return env.tracks_pred
