import torch
from torch import nn
import numpy as np
import gymnasium as gym

from sample_factory.model.encoder import Encoder

import torch
from torch import nn
import numpy as np

class CrafterRewardEncoder(Encoder):
    def __init__(self, cfg, obs_space):
        super().__init__(cfg)

        # --- Stats Processing Head ---
        # obs_space["stats"] should be the flattened inventory + achievements
        stats_dim = obs_space["stats"].shape[0]

        self.stats_mlp = nn.Sequential(
            nn.Linear(stats_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        # --- Reward Output Head ---
        # Output a single scalar representing the predicted reward.
        self.reward_fn = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

        self.device = "cuda" if cfg.device in ["gpu", "cuda"] and torch.cuda.is_available() else "cpu"
        self.to(self.device)

    def forward(self, obs_dict):
        stats = obs_dict["stats"].to(self.device).float()

        stats_features = self.stats_mlp(stats)
        x = self.reward_fn(stats_features)

        return x

    def forward_pair(self, obs_pair_batch: list):
        """
        For pair preferences, pass a list of observation pairs. 
        Expected input format: 
        [[{"stats": stats1}, {"stats": stats2}], ...]
        """
        B = len(obs_pair_batch)
        
        stats = []
        for obs_pair in obs_pair_batch:
            stats.append(obs_pair[0]["stats"])
            stats.append(obs_pair[1]["stats"])
            
        if isinstance(stats[0], np.ndarray):
            stats = torch.from_numpy(np.stack(stats))
        else:
            stats = torch.stack(stats)
            
        batch_obs_dict = {
            "stats": stats
        }

        x = self.forward(batch_obs_dict)
        
        return x.reshape(B, 2, -1)

    def forward_batch_time(self, obs_dict):
        """
        Used during RL training from Sample Factory. 
        """
        return self.forward(obs_dict)

class RunningMeanStd(object):
    # https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
    def __init__(self, device, epsilon=1e-4, shape=()):
        self.mean = torch.zeros(shape).to(device)
        self.var = torch.ones(shape).to(device)
        self.count = epsilon

    def update(self, x):
        batch_mean = torch.mean(x, dim=0)
        batch_var = torch.var(x, dim=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * (self.count)
        m_b = batch_var * (batch_count)
        M2 = m_a + m_b + torch.square(delta) * self.count * batch_count / (self.count + batch_count)
        new_var = M2 / (self.count + batch_count)

        new_count = batch_count + self.count

        self.mean = new_mean
        self.var = new_var
        self.count = new_count