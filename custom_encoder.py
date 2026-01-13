import torch
from torch import nn

from sample_factory.model.encoder import Encoder
from sample_factory.model.model_utils import nonlinearity


class MiniHackEncoder(Encoder):
    def __init__(self, cfg, obs_space):
        super().__init__(cfg)

        encoding_dim = 128
        self.encoding_dim = encoding_dim

        entity_dim = 64
        message_dim = 32

        # there are 5991 entities
        self.observation_embedding = nn.Embedding(5991, entity_dim)
        # 256 embeddings, for 8bit ascii encoding, set pad index to 0 (no character present)
        self.message_embedding = nn.Embedding(256, message_dim, padding_idx=0)

        # Convnet for full entity observations
        self.full_obs_convnet = nn.Sequential(
            nn.Conv2d(entity_dim, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 8, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Flatten(),
        )

        # Convnet for the cropped observations
        self.crop_obs_convnet = nn.Sequential(
            nn.Conv2d(entity_dim, 16, kernel_size=3, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Flatten(),
        )

        # MLP for statistics
        self.stats_mlp = nn.Sequential(
            nn.LazyLinear(64),
            nn.ReLU(),
            nn.LazyLinear(64),
            nn.ReLU()
        )

        # 6 layer 1d convnet with pooling on 1st, 2nd and 6th layers
        self.message_convnet = nn.Sequential(
            nn.Conv1d(message_dim, 64, kernel_size=7),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=3),
            nn.Conv1d(64, 64, kernel_size=7),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=3),
            nn.Conv1d(64, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=3),
            nn.Flatten(),
            nn.LazyLinear(128),
            nn.ReLU(),
            nn.LazyLinear(128),
            nn.ReLU(),
        )

        # encoding dim
        self.fully_connected = nn.Sequential(
            nn.LazyLinear(encoding_dim),
            nn.ReLU(),
            nn.Linear(encoding_dim, encoding_dim),
            nn.ReLU(),
        )

    def forward(self, obs_dict):
        # Handle list of dicts (batch)
        glyphs = torch.tensor(obs_dict["glyphs"], dtype=torch.long)
        glyphs_crop = torch.tensor(obs_dict["glyphs_crop"], dtype=torch.long)
        message = torch.tensor(obs_dict["message"], dtype=torch.long)
        stats = torch.tensor(obs_dict["blstats"], dtype=torch.float)

        representation = []
        
        # Glyphs
        g_emb = self.observation_embedding(glyphs).permute(0, 3, 1, 2)
        representation.append(self.full_obs_convnet(g_emb))

        # Crops
        c_emb = self.observation_embedding(glyphs_crop).permute(0, 3, 1, 2)
        representation.append(self.crop_obs_convnet(c_emb))

        # Messages
        m_emb = self.message_embedding(message).permute(0, 2, 1)
        representation.append(self.message_convnet(m_emb))

        # Stats
        representation.append(self.stats_mlp(stats))

        # Combine everything
        vector = self.fully_connected(torch.cat(representation, dim=-1))
        normalised = nn.functional.normalize(vector, p=2, dim=1)

        return normalised

    def get_out_size(self) -> int:
        return self.encoding_dim
    


