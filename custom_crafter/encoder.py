import torch
import torch.nn as nn
from sample_factory.model.encoder import Encoder

class CrafterEncoder(Encoder):
    def __init__(self, cfg, obs_space):
        super().__init__(cfg)

        self.encoding_dim = 256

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
            dummy_img = torch.zeros(1, img_shape[2], img_shape[0], img_shape[1])
            out_img_size = self.image_convnet(dummy_img).shape[1]

            stats_dim = obs_space["stats"].shape[0]

        self.stats_mlp = nn.Sequential(
            nn.Linear(stats_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        total_concat_size = out_img_size + 128

        self.fully_connected = nn.Sequential(
            nn.Linear(total_concat_size, self.encoding_dim),
            nn.ReLU(),
            nn.Linear(self.encoding_dim, self.encoding_dim),
            nn.ReLU(),
        )

    def forward(self, obs_dict):
        image = obs_dict["image"].float() / 255.0
        
        image = image.permute(0, 3, 1, 2)

        stats = obs_dict["stats"]

        img_features = self.image_convnet(image)
        stats_features = self.stats_mlp(stats)

        vector = self.fully_connected(torch.cat([img_features, stats_features], dim=-1))
        
        normalised = nn.functional.normalize(vector, p=2, dim=1)

        return normalised

    def get_out_size(self) -> int:
        return self.encoding_dim