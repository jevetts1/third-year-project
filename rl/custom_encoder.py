import torch
from torch import nn
import gymnasium as gym

from sample_factory.model.encoder import Encoder

class MiniHackEncoder(Encoder):
    def __init__(self, cfg, obs_space):
        super().__init__(cfg)

        encoding_dim = 128
        self.encoding_dim = encoding_dim

        entity_dim = 64
        message_dim = 32
        
        # --- Embeddings ---
        # Increased to 6500 for safety against out-of-bounds indices
        self.observation_embedding = nn.Embedding(6500, entity_dim)
        self.message_embedding = nn.Embedding(500, message_dim, padding_idx=0)

        # --- 1. Full Observation ConvNet ---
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

        # --- 2. Cropped Observation ConvNet ---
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

        # --- 3. Message ConvNet (Feature Extractor) ---
        # We split the linear layers off to calculate size dynamically
        self.message_cnn_features = nn.Sequential(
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
        )

        # --- Calculate Output Sizes (The "Non-Lazy" Logic) ---
        with torch.no_grad():
            # Calculate Full Obs size: (1, 64, 21, 79)
            # We use the shapes from obs_space if available, or hardcode defaults
            h, w = obs_space["glyphs"].shape if "glyphs" in obs_space else (21, 79)
            dummy_full = torch.zeros(1, entity_dim, h, w)
            out_full_size = self.full_obs_convnet(dummy_full).shape[1]

            # Calculate Crop Obs size: (1, 64, 9, 9)
            hc, wc = obs_space["glyphs_crop"].shape if "glyphs_crop" in obs_space else (9, 9)
            dummy_crop = torch.zeros(1, entity_dim, hc, wc)
            out_crop_size = self.crop_obs_convnet(dummy_crop).shape[1]

            # Calculate Message size: (1, 32, 256)
            msg_len = obs_space["message"].shape[0] if "message" in obs_space else 256
            dummy_msg = torch.zeros(1, message_dim, msg_len)
            out_msg_size = self.message_cnn_features(dummy_msg).shape[1]
            
            # Stats size
            stats_dim = obs_space["blstats"].shape[0]

        # --- Define Linear Layers with Calculated Sizes ---
        
        # MLP for statistics
        self.stats_mlp = nn.Sequential(
            nn.Linear(stats_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        # Message Head (attached to cnn features)
        self.message_mlp_head = nn.Sequential(
            nn.Linear(out_msg_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        # Final Fusion Layer
        total_concat_size = out_full_size + out_crop_size + 128 + 64 
        # (128 from message head, 64 from stats mlp)
        
        self.fully_connected = nn.Sequential(
            nn.Linear(total_concat_size, encoding_dim),
            nn.ReLU(),
            nn.Linear(encoding_dim, encoding_dim),
            nn.ReLU(),
        )

    def forward(self, obs_dict):
        # 1. Inputs & Clamping (Safety)
        glyphs = obs_dict["glyphs"].long()
        glyphs = glyphs.clamp(0, self.observation_embedding.num_embeddings - 1)
        
        glyphs_crop = obs_dict["glyphs_crop"].long()
        glyphs_crop = glyphs_crop.clamp(0, self.observation_embedding.num_embeddings - 1)
        
        message = obs_dict["message"].long()
        message = message.clamp(0, self.message_embedding.num_embeddings - 1)
        
        stats = obs_dict["blstats"]

        representation = []
        
        # 2. Process Glyphs
        g_emb = self.observation_embedding(glyphs).permute(0, 3, 1, 2)
        representation.append(self.full_obs_convnet(g_emb))

        # 3. Process Crops
        c_emb = self.observation_embedding(glyphs_crop).permute(0, 3, 1, 2)
        representation.append(self.crop_obs_convnet(c_emb))

        # 4. Process Messages (CNN -> MLP)
        m_emb = self.message_embedding(message).permute(0, 2, 1)
        m_feats = self.message_cnn_features(m_emb)
        representation.append(self.message_mlp_head(m_feats))

        # 5. Process Stats
        representation.append(self.stats_mlp(stats))

        # 6. Combine
        vector = self.fully_connected(torch.cat(representation, dim=-1))
        normalised = nn.functional.normalize(vector, p=2, dim=1)

        return normalised

    def get_out_size(self) -> int:
        return self.encoding_dim