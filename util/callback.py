from pytorch_lightning import Callback
import os 
import shutil
from util.vis import paste_patch_clipped
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import sync_envs_normalization
import numpy as np
import cv2
from script.vis.vis_evaluate_result import make_video
import numpy as np
from util.evaluation import evaluate_policy
#from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import unwrap_vec_normalize
import torch

class IncreaseSequenceLengthCallback(Callback):
    def __init__(self, unroll_factor=4, schedule=[40000, 20000, 10000]):
        self.unroll_factor = unroll_factor
        self.schedule = schedule
        self.idx_schedule = 0

    def on_train_batch_end(self, *args):
        if (
            self.idx_schedule < len(self.schedule)
            and args[0].global_step > self.schedule[self.idx_schedule]
        ):
            args[1].unrolls = min(
                args[1].max_unrolls, self.unroll_factor * args[1].unrolls
            )
            self.idx_schedule += 1
            print(
                f"Increasing unrolls: {self.idx_schedule}, {self.schedule[self.idx_schedule]}, {args[0].global_step}"
            )

class VisCallBack(BaseCallback):
    def __init__(
        self,
        out_dir: str,
        vis_every: int = 10000,
        keep_worker_files: bool = True,
        verbose=0,
        init_step = 0
    ):
        super().__init__(verbose)
        self.out_dir = out_dir
        self.vis_every = int(vis_every)
        self.keep_worker_files = keep_worker_files
        os.makedirs(out_dir, exist_ok = True)
        self.next_t = init_step+self.vis_every
        self.vis_this_rollout = False
        self.vis_image_list = []
        
        

    def _on_rollout_start(self):
        t = self.num_timesteps
        self.vis_image_list= []
        if not self.vis_this_rollout and t>self.next_t:
            self.vis_this_rollout = True
            
    def _on_step(self) -> bool:
        t = self.num_timesteps

        if self.vis_every <= 0 or self.vis_this_rollout != True:
            return True

        infos = self.locals.get("infos", None)
        if not infos:
            return True

        if "prev_ts_image" in infos[0] and infos[0]["prev_ts_image"] is not None:
            img = infos[0]["prev_ts_image"]
            print(infos[0]["current_center"])
            img = paste_patch_clipped(np.ones((480, 640, 3), dtype=np.uint8)*255, img, infos[0])
            #out_path = os.path.join(self.out_dir, f"vis_{t:010d}_{self.locals.get('n_steps', '')}.png")
            #cv2.imwrite(out_path, img)
            self.vis_image_list.append(img)
        return True
    
    def _on_rollout_end(self):
        if self.vis_this_rollout:
            t = self.num_timesteps
            out_path = os.path.join(self.out_dir, f"vis_{t:01d}.mp4")
            make_video(self.vis_image_list, out_path, fps=10)
            self.vis_this_rollout = False
            self.next_t += self.vis_every
            

class VisCallBack_debug(BaseCallback):
    def __init__(
        self,
        out_dir: str,
        vis_every: int = 10000,
        keep_worker_files: bool = True,
        verbose=0,
        init_step = 0
    ):
        super().__init__(vezrbose)
        self.out_dir = out_dir
        self.vis_every = int(vis_every)
        self.keep_worker_files = keep_worker_files
        os.makedirs(out_dir, exist_ok = True)
        self.next_t = init_step+self.vis_every
        self.vis_this_rollout = False
        self.vis_image_list = []
        
        

    def _on_rollout_start(self):
        t = self.num_timesteps
        self.vis_image_list= []
        if not self.vis_this_rollout and t>self.next_t:
            self.vis_this_rollout = True
            
    def _on_step(self) -> bool:
        t = self.num_timesteps

        if self.vis_every <= 0 or self.vis_this_rollout != True:
            return True

        infos = self.locals.get("infos", None)
        if not infos:
            return True

        if "prev_ts_image" in infos[0] and infos[0]["prev_ts_image"] is not None:
            img = infos[0]["prev_ts_image"]
            print(infos[0]["current_center"])
            img = paste_patch_clipped(np.ones((480, 640, 3), dtype=np.uint8)*255, img, infos[0])
            #out_path = os.path.join(self.out_dir, f"vis_{t:010d}_{self.locals.get('n_steps', '')}.png")
            #cv2.imwrite(out_path, img)
            self.vis_image_list.append(img)
        return True
    
    def _on_rollout_end(self):
        if self.vis_this_rollout:
            t = self.num_timesteps
            out_path = os.path.join(self.out_dir, f"vis_{t:01d}.mp4")
            make_video(self.vis_image_list, out_path, fps=10)
            self.vis_this_rollout = False
            self.next_t += self.vis_every
    
class SaveCallBack(BaseCallback):
    def __init__(
        self,
        run_name: str,
        save_every: int = 50_000,
        verbose=0,
        init_step = 0
    ):
        super().__init__(verbose)
        self.run_name = run_name
        self.save_every = int(save_every)
        self.next_t = init_step + self.save_every
        
        
    
    def _on_rollout_end(self) -> bool:
        t = self.num_timesteps

        if self.save_every > 0 and (t>=self.next_t):
            
            self.model.save(f"{self.run_name}_{t}_model")
            if hasattr(self.training_env, "save"):
                stats_path = f"{self.run_name}_{t}_rms.pkl"
                self.training_env.save(stats_path)
                print("vecnormalize saved rms")
            self.next_t += self.save_every
    
    def _on_step(self):
        return True
    
class EpisodeLogCallback(BaseCallback):
    def __init__(
            self, log_every: int= 20000, verbose=0, init_step = 0
    ):
        super().__init__(verbose)
        self.log_every = log_every
        self.log_this = False
        self.seq_info = []
        self.next_t = init_step + self.log_every
    
    def _on_rollout_start(self):
        t = self.num_timesteps
        self.seq_info = []
        if not self.log_this and t>self.next_t:
            self.log_this = True
    
    def _on_step(self):
        t = self.num_timesteps
        if self.log_every <= 0 or self.log_this != True:
            return True
        
        infos = self.locals.get("infos", None)
        if not infos:
            return True
        self.seq_info.append(infos[0])
        return True
        
    def _on_rollout_end(self):
        t = self.num_timesteps
        if self.log_this:
            read_ts = [info["time_elapsed"]["read_ts"] for info in self.seq_info]
            concat_ts = [info["time_elapsed"]["concat_ts"] for info in self.seq_info]
            time_infer = [info["time_elapsed"]["time_infer"] for info in self.seq_info]
            self.logger.record("time/read_ts", sum(read_ts)/len(read_ts))
            self.logger.record("time/concat_ts", sum(concat_ts)/len(concat_ts))
            self.logger.record("time/time_infer", sum(time_infer)/len(time_infer))
            self.logger.dump(step=t)
            self.log_this = False
            self.next_t += self.log_every

class SyncEvalCallback(EvalCallback):
    def _on_step(self) -> bool:
        # print("SyncEvalCallback _on_step called")
        infos = self.locals.get("infos", None)

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            
            if self.training_env is not None and self.eval_env is not None:
                sync_envs_normalization(self.training_env, self.eval_env)
                
                if hasattr(self.eval_env, "training"):
                    self.eval_env.training = False
                if hasattr(self.eval_env, "norm_reward"):
                    self.eval_env.norm_reward = False
                    
                print(f"[@Step {self.num_timesteps}] Statistics synced from train_env to eval_env.")

        res = super()._on_step()
        if res is False:
            import pdb; pdb.set_trace()
        return res
    
class DirectEvalCallback(EvalCallback):
    def __init__(self, *args, out_dir: str = "eval_vis", vis_every: int = 10000, **kwargs):
        super().__init__(*args, **kwargs)
        self.out_dir = out_dir
        self.vis_every = vis_every
        os.makedirs(self.out_dir, exist_ok=True)
        self.last_vis_step = 0
        self.total_eval_episodes_left = 20
        self.rewards_for_stats = []
        
        self.reward_ = []
        self.action_ = []
        self.name_ = []
        self.vis_image_list = []
        self.vis_env_index = 0

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.reward_ = []
            self.name_ = []
            self.action_ = []
            self.vis_image_list = []

            # Sync training and eval env if there is VecNormalize
            if self.model.get_vec_normalize_env() is not None:
                try:
                    sync_envs_normalization(self.training_env, self.eval_env)
                except AttributeError as e:
                    raise AssertionError(
                        "Training and eval env are not wrapped the same way, "
                        "see https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html#evalcallback "
                        "and warning above."
                    ) from e
                
            self._is_success_buffer = []
            def eval_step_callback(local_vars, _global_vars):
            
                infos = local_vars['infos']
                model = local_vars['model']
                actions = local_vars['actions']
                observations = local_vars['observations']
                obs_tensor, _ = model.policy.obs_to_tensor(observations)
                self.vis_env_index = np.argmax(local_vars["episode_count_targets"] != 0)

                values = model.policy.predict_values(obs_tensor).detach().cpu().numpy()
                model.policy.zero_grad()
                current_obs = {k: v.detach().clone().requires_grad_(True) for k, v in obs_tensor.items()}
                distribution = model.policy.get_distribution(current_obs)
                probs = distribution.distribution.probs[self.vis_env_index].detach().cpu().numpy()                
                actions_tensor = torch.as_tensor(actions).to(model.device)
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
                s_vis = policy_saliencies["feature_map"][self.vis_env_index]
                s_vis = (s_vis-s_vis.min())/(s_vis.max()- s_vis.min() + 1e-8)
                s_vis = (s_vis*255).astype(np.uint8)
                s_vis = cv2.resize(s_vis, (62,62), interpolation=cv2.INTER_LINEAR)
                s_vis = s_vis[..., np.newaxis]
                model.policy.zero_grad()


                # print(local_vars['actions'])
                if len(infos) > 0:
                    self.reward_.append(float(infos[self.vis_env_index].get("reward", 0)))
                    self.action_.append(float(infos[self.vis_env_index].get("action", 0)))
                    self.name_ = [info.get('scene_name', 'unknown') for info in infos]

                    if "prev_ts_image" in infos[self.vis_env_index] and infos[self.vis_env_index]["prev_ts_image"] is not None:
                        img = infos[self.vis_env_index]["prev_ts_image"]
                        img = paste_patch_clipped(np.ones((480, 640, 3), dtype=np.uint8)*255, img, infos[self.vis_env_index], probs = probs, state_value = values[self.vis_env_index], s_vis = s_vis)
                        self.vis_image_list.append(img)

            episode_rewards, episode_lengths = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
                callback=eval_step_callback,
            )
            mean_reward, std_reward = np.mean(episode_rewards), np.std(episode_rewards)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(episode_lengths)
            self.last_mean_reward = mean_reward
            self.total_eval_episodes_left -= 1
            self.rewards_for_stats.append(float(mean_reward))
            self.logger.record("eval/mean_reward", mean_reward)

            if len(self.vis_image_list) > 0:
                t = self.num_timesteps
                video_path = os.path.join(self.out_dir, f"eval_vis_{t:010d}_r_{float(episode_rewards[0]):.2f}.mp4")
                for image in self.vis_image_list:
                    cv2.putText(image, f"total_reward: {float(episode_rewards[0]):.2f}", (15, 60), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                make_video(self.vis_image_list, video_path, fps=10)
                print(f"Saved evaluation video to {video_path}")
        return True
    
class DirectEvalCallback_fordebug(EvalCallback):
    def __init__(self, *args, out_dir: str = "eval_vis", vis_every: int = 10000, **kwargs):
        super().__init__(*args, **kwargs)
        self.out_dir = out_dir
        self.vis_every = vis_every
        os.makedirs(self.out_dir, exist_ok=True)
        self.last_vis_step = 0
        self.total_eval_episodes_left = 20
        self.rewards_for_stats = []
        
        self.reward_ = []
        self.action_ = []
        self.name_ = []
        self.vis_image_list = []
        self.vis_env_index = 0

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0 and self.total_eval_episodes_left > 0:
            self.reward_ = []
            self.name_ = []
            self.action_ = []
            self.vis_image_list = []

            # Sync training and eval env if there is VecNormalize
            if self.model.get_vec_normalize_env() is not None:
                try:
                    sync_envs_normalization(self.training_env, self.eval_env)
                except AttributeError as e:
                    raise AssertionError(
                        "Training and eval env are not wrapped the same way, "
                        "see https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html#evalcallback "
                        "and warning above."
                    ) from e
                
            self._is_success_buffer = []
            def eval_step_callback(local_vars, _global_vars):
            
                infos = local_vars['infos']
                model = local_vars['model']
                actions = local_vars['actions']
                observations = local_vars['observations']
                obs_tensor, _ = model.policy.obs_to_tensor(observations)
                self.vis_env_index = np.argmax(local_vars["episode_count_targets"] != 0)

                values = model.policy.predict_values(obs_tensor).detach().cpu().numpy()
                model.policy.zero_grad()
                current_obs = {k: v.detach().clone().requires_grad_(True) for k, v in obs_tensor.items()}
                distribution = model.policy.get_distribution(current_obs)
                probs = distribution.distribution.probs[self.vis_env_index].detach().cpu().numpy()                
                actions_tensor = torch.as_tensor(actions).to(model.device)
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
                s_vis = policy_saliencies["feature_map"][self.vis_env_index]
                s_vis = (s_vis-s_vis.min())/(s_vis.max()- s_vis.min() + 1e-8)
                s_vis = (s_vis*255).astype(np.uint8)
                s_vis = cv2.resize(s_vis, (62,62), interpolation=cv2.INTER_LINEAR)
                s_vis = s_vis[..., np.newaxis]
                model.policy.zero_grad()


                # print(local_vars['actions'])
                if len(infos) > 0:
                    self.reward_.append(float(infos[self.vis_env_index].get("reward", 0)))
                    self.action_.append(float(infos[self.vis_env_index].get("action", 0)))
                    self.name_ = [info.get('scene_name', 'unknown') for info in infos]

                    if "prev_ts_image" in infos[self.vis_env_index] and infos[self.vis_env_index]["prev_ts_image"] is not None:
                        img = infos[self.vis_env_index]["prev_ts_image"]
                        img = paste_patch_clipped(np.ones((480, 640, 3), dtype=np.uint8)*255, img, infos[self.vis_env_index], probs = probs, state_value = values[self.vis_env_index], s_vis = s_vis)
                        self.vis_image_list.append(img)

            episode_rewards, episode_lengths = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
                callback=eval_step_callback, custom_action_period=4
            )
            mean_reward, std_reward = np.mean(episode_rewards), np.std(episode_rewards)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(episode_lengths)
            self.last_mean_reward = mean_reward
            self.total_eval_episodes_left -= 1
            self.rewards_for_stats.append(float(mean_reward))
            self.logger.record("eval/mean_reward", mean_reward)

            if len(self.vis_image_list) > 0:
                t = self.num_timesteps
                video_path = os.path.join(self.out_dir, f"eval_vis_{t:010d}_r_{float(episode_rewards[0]):.2f}.mp4")
                for image in self.vis_image_list:
                    cv2.putText(image, f"total_reward: {float(episode_rewards[0]):.2f}", (15, 60), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                make_video(self.vis_image_list, video_path, fps=10)
                print(f"Saved evaluation video to {video_path}")

        return True