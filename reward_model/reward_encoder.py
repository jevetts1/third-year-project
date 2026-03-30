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

        # --- Image Processing Head ---
        self.image_convnet = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            img_shape = obs_space["image"].shape
            # PyTorch Conv2D expects (Batch, Channels, Height, Width)
            dummy_img = torch.zeros(1, img_shape[2], img_shape[0], img_shape[1])
            out_img_size = self.image_convnet(dummy_img).shape[1]

        # --- Stats Processing Head ---
        stats_dim = obs_space["stats"].shape[0]

        self.stats_mlp = nn.Sequential(
            nn.Linear(stats_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        # --- Reward Output Head ---
        # Instead of outputting a normalized embedding vector like the CrafterEncoder, 
        # we reduce it down to a single scalar (1) representing the predicted reward.
        total_concat_size = out_img_size + 128

        self.reward_fn = nn.Sequential(
            nn.Linear(total_concat_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

        self.device = "cuda" if cfg.device in ["gpu", "cuda"] and torch.cuda.is_available() else "cpu"
        self.to(self.device)

    def forward(self, obs_dict):
        image = obs_dict["image"].to(self.device).float() / 255.0
        
        if image.shape[-1] == 3:
            image = image.permute(0, 3, 1, 2)

        stats = obs_dict["stats"].to(self.device).float()

        img_features = self.image_convnet(image)
        stats_features = self.stats_mlp(stats)

        x = torch.cat([img_features, stats_features], dim=-1)
        x = self.reward_fn(x)

        return x

    def forward_pair(self, obs_pair_batch: list):
        """
        For pair preferences, pass a list of observation pairs. 
        Expected input format: 
        [[{"image": img1a, "stats": stat1a}, {"image": img1b, "stats": stat1b}], ...]
        """
        B = len(obs_pair_batch)
        
        images = []
        stats = []
        for obs_pair in obs_pair_batch:
            images.append(obs_pair[0]["image"])
            images.append(obs_pair[1]["image"])
            stats.append(obs_pair[0]["stats"])
            stats.append(obs_pair[1]["stats"])
            
        if isinstance(images[0], np.ndarray):
            images = torch.from_numpy(np.stack(images))
            stats = torch.from_numpy(np.stack(stats))
        else:
            images = torch.stack(images)
            stats = torch.stack(stats)
            
        batch_obs_dict = {
            "image": images,
            "stats": stats
        }

        x = self.forward(batch_obs_dict)
        
        return x.reshape(B, 2, -1)

    def forward_batch_time(self, obs_dict):
        """
        Used during RL training from Sample Factory. 
        Because Crafter inputs are standard images and numbers, we don't have to jump 
        out of PyTorch to use a text embedding model. We can just pipe the batch 
        straight into the standard forward pass!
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