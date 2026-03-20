import gymnasium as gym
import numpy as np
import os
import pickle
from copy import deepcopy
    
class ObsSavingWrapper(gym.Wrapper):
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