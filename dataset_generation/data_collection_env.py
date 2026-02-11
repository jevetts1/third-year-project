import gymnasium as gym
import numpy as np
import os
from uuid import uuid4
import pickle
from copy import deepcopy

class ObsSavingWrapper(gym.Wrapper):
    def __init__(self, env, save_dir, training_iter):
        super().__init__(env)
        self.episode_obs = []
        self.save_file_path = os.path.join(save_dir, f"iter_{training_iter}.pkl")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if any(obs["message"]):
            self.episode_obs = [deepcopy(obs)]
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        
        # only collect observations with messages
        if not done and any(obs["message"]):
            self.episode_obs.append(deepcopy(obs))

        else:
            if os.path.exists(self.save_file_path):
                with open(self.save_file_path, "rb") as f:
                    existing = pickle.load(f)
                    data = existing + self.episode_obs
            
            else:
                data = self.episode_obs

            with open(self.save_file_path, "wb") as f:
                pickle.dump(data, f)
        
            self.episode_obs = []

        return obs, reward, done, truncated, info