import gymnasium as gym
import numpy as np
import os
import pickle
from copy import deepcopy
from collections import defaultdict
    
class ObsSavingWrapperOld(gym.Wrapper):
    def __init__(self, env, save_dir, training_iter):
        super().__init__(env)
        self.collected_obs = []
        self.save_file_path = os.path.join(save_dir, f"iter_{training_iter}.pkl")

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        
        # only collect observations with messages
        if not done and np.any(obs["message"]):
            self.collected_obs.append(deepcopy(obs))

        return obs, reward, done, truncated, info
    
    def close(self):
        with open(self.save_file_path, "wb") as f:
            pickle.dump(self.collected_obs, f)

        self.env.close()


class ObsSavingWrapper(gym.Wrapper):
    def __init__(self, env, save_dir, training_iter):
        super().__init__(env)
        self.collected_obs = []
        self.save_file_path = os.path.join(save_dir, f"iter_{training_iter}.pkl")
        self.prev_obs = None

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Store the initial observation to compute the first diff
        self.prev_obs = deepcopy(obs)
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        
        # only collect observations with messages
        if not done and np.any(obs["message"]):
            diff_obs = {}
            for key, value in obs.items():
                # Only perform diff on blstats
                if key == "blstats":
                    # Cast to int32 before subtracting to prevent uint8 underflow
                    diff_obs[key] = value.astype(np.int32) - self.prev_obs[key].astype(np.int32)
                else:
                    diff_obs[key] = deepcopy(value)
                    
            self.collected_obs.append(diff_obs)

        # Always update prev_obs for the next step's calculation
        self.prev_obs = deepcopy(obs)

        return obs, reward, done, truncated, info
    
    def close(self):
        with open(self.save_file_path, "wb") as f:
            pickle.dump(self.collected_obs, f)

        self.env.close()


from dataset_generation.generate_dataset import STATS_DICT

class EpisodicStatsWrapper(gym.Wrapper):
    score_idx = STATS_DICT.index("score")
    hitpoints_idx = STATS_DICT.index("hitpoints")

    def __init__(self, env):
        super().__init__(env)
        self.current_episode_extrinsic = 0.0

    def reset(self, **kwargs):
        self.current_episode_extrinsic = 0.0
        obs, info = self.env.reset(**kwargs)
        self.prev_obs = obs
        return obs, info

    def step(self, action):
        # Collect blstats before stepping since final obs returns zeros
        blstats = self.prev_obs["blstats"]
        current_score = int(blstats[self.score_idx])
        current_hitpoints = int(blstats[self.hitpoints_idx])

        self.prev_obs, reward, terminated, truncated, info = self.env.step(action)
        
        self.current_episode_extrinsic += reward

        if terminated or truncated:
            info["true_objective"] = self.current_episode_extrinsic
            
            if "episode_extra_stats" not in info:
                info["episode_extra_stats"] = {}
                
            info["episode_extra_stats"]["extrinsic_episode_return"] = self.current_episode_extrinsic
            info["episode_extra_stats"]["final_score"] = current_score
            info["episode_extra_stats"]["final_hitpoints"] = current_hitpoints
            
            # add in metric to track success rate
            
            self.current_episode_extrinsic = 0.0
            
        return self.prev_obs, reward, terminated, truncated, info
    
class MessageWrapper(gym.Wrapper):
    """Keep some statistic about the messages."""

    def __init__(self, env):
        super().__init__(env)
        self.messages_dict = defaultdict(int)

        obs_spaces = {
            "msg_count": gym.spaces.Box(0., 1., shape=(1,), dtype=np.float32),
        }

        obs_spaces.update([(k, self.env.observation_space[k]) for k in self.env.observation_space])
        self.observation_space = gym.spaces.Dict(obs_spaces)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)

        obs['msg_count'] = np.array([1.]).astype(np.float32)
        msg = bytes(obs['message'])
        self.messages_dict[msg] += 1
        obs['msg_count'] = np.array([self.messages_dict[msg]]).astype(np.float32)

        return obs, reward, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.messages_dict = defaultdict(int)

        obs['msg_count'] = np.array([1.]).astype(np.float32)
        msg = bytes(obs['message'])
        self.messages_dict[msg] += 1
        obs['msg_count'] = np.array([self.messages_dict[msg]]).astype(np.float32)

        return obs, info