import torch
from torch import nn

from rl.custom_encoders import MiniHackEncoder

class RewardEncoder(MiniHackEncoder):
    def __init__(self, cfg, obs_space):
        super().__init__(cfg, obs_space)

        self.reward_fn = nn.Sequential(
            nn.ReLU(),
            nn.Linear(self.get_out_size(), 1),
        )

        self.to("cuda" if torch.cuda.is_available() else "cpu")

    def forward(self, obs_dict):
        encoded = super().forward(obs_dict)
        reward = self.reward_fn(encoded)
        return reward

    def forward_pairs(self, obs_pair):
        return self.forward(obs_pair[0]), self.forward(obs_pair[1])