import gymnasium as gym
import numpy as np
import os
from uuid import uuid4
import pickle

class ObsSavingWrapper(gym.Wrapper):
    def __init__(self, env, save_dir, training_iter):
        super().__init__(env)
        self.episode_obs = []
        self.save_dir = os.path.join(save_dir, f"iter_{training_iter}")
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self.episode_obs = [obs]
        return obs

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        self.episode_obs.append(obs)

        if done:
            path = os.path.join(self.save_dir, f"{uuid4().hex}.pkl")
            print("saving path", path)
            with open(path, "wb") as f:
                pickle.dump(self.episode_obs, f)
        
        self.episode_obs = []

        return obs, reward, done, truncated, info