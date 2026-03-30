import gymnasium as gym
import numpy as np
from gymnasium import spaces
from copy import deepcopy
import os
import pickle

class CrafterGymnasiumWrapper(gym.Wrapper):
    """
    Adapts the Crafter environment to the Gymnasium API standard.
    Injects missing base properties to satisfy deep wrapper chains.
    """

    def __init__(self, env):
        super().__init__(env)
        
        # Inject standard Gymnasium base properties directly into the Crafter env.
        # This prevents AttributeError when standard wrappers recursively call env.unwrapped.
        if not hasattr(self.env, "unwrapped"):
            self.env.unwrapped = self.env
            
        if not hasattr(self.env, "render_mode"):
            self.env.render_mode = "rgb_array"
            
        if not hasattr(self.env, "spec"):
            self.env.spec = None
            
        if not hasattr(self.env, "metadata"):
            self.env.metadata = {"render_modes": ["rgb_array"]}

        self.env.reset()
        player = self.env._player
        
        self._inventory_keys = sorted(player.inventory.keys())
        self._achievement_keys = sorted(player.achievements.keys())
        self._stats_dim = len(self._inventory_keys) + len(self._achievement_keys)
        
        self.action_space = spaces.Discrete(self.env.action_space.n)
        self.observation_space = spaces.Dict({
            "image": spaces.Box(
                low=0, 
                high=255, 
                shape=self.env.observation_space.shape, 
                dtype=np.uint8
            ),
            "stats": spaces.Box(
                low=-np.inf, 
                high=np.inf, 
                shape=(self._stats_dim,), 
                dtype=np.float32
            )
        })

    def _get_stats(self):
        player = self.env._player
        
        inventory_stats = [
            float(player.inventory[key]) for key in self._inventory_keys
        ]
        
        achievement_stats = [
            float(player.achievements[key] > 0) for key in self._achievement_keys
        ]
        
        return np.array(inventory_stats + achievement_stats, dtype=np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.env._seed = seed
            
        obs = self.env.reset()

        info = {
            "inventory": self.env._player.inventory.copy(),
            "achievements": self.env._player.achievements.copy()
        }
        
        wrapped_obs = {
            "image": obs,
            "stats": self._get_stats(),
        }
        
        return wrapped_obs, info

    def step(self, action):
        obs, reward, terminated, info = self.env.step(action)
        
        truncated = bool(self.env._length and self.env._step >= self.env._length)
        
        wrapped_obs = {
            "image": obs,
            "stats": self._get_stats()
        }
        
        return wrapped_obs, reward, terminated, truncated, info

    def close(self):
        if hasattr(self.env, "close"):
            self.env.close()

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

        if not done:
            self.collected_obs.append({"obs": obs, "inventory": info["inventory"], "achievements": info["achievements"]})

        return obs, reward, done, truncated, info
    
    def close(self):
        with open(self.save_file_path, "wb") as f:
            pickle.dump(self.collected_obs, f)

        self.env.close()

import gymnasium as gym

class EpisodicStatsWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.current_episode_extrinsic = 0.0

    def reset(self, **kwargs):
        self.current_episode_extrinsic = 0.0
        obs, info = self.env.reset(**kwargs)
        self.prev_obs = obs
        return obs, info

    def step(self, action):
        self.prev_obs, reward, terminated, truncated, info = self.env.step(action)
        
        self.current_episode_extrinsic += reward

        if terminated or truncated:
            info["true_objective"] = self.current_episode_extrinsic
            
            if "episode_extra_stats" not in info:
                info["episode_extra_stats"] = {}
                
            info["episode_extra_stats"]["extrinsic_episode_return"] = self.current_episode_extrinsic
            
            if "inventory" in info:
                for item_name, count in info["inventory"].items():
                    info["episode_extra_stats"][f"inventory/{item_name}"] = count
            
            if "achievements" in info:
                total_unlocked = 0
                for ach_name, is_unlocked in info["achievements"].items():
                    unlocked_flag = float(is_unlocked >= 1)
                    info["episode_extra_stats"][f"achievement/{ach_name}"] = unlocked_flag
                    total_unlocked += unlocked_flag
                
                info["episode_extra_stats"]["achievement/total_unlocked"] = total_unlocked
                info["episode_extra_stats"]["success_rate_crafter_score"] = (total_unlocked / 22.0) * 100.0
            
            self.current_episode_extrinsic = 0.0
            
        return self.prev_obs, reward, terminated, truncated, info