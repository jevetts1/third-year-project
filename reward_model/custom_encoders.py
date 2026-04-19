import torch
from torch import nn
import numpy as np
import gymnasium as gym

from sample_factory.model.encoder import Encoder

from dataset_generation.generate_dataset import transform_blstats, transform_message
from sentence_transformers import SentenceTransformer

class MiniHackEncoder(Encoder):
    def __init__(self, cfg, obs_space):
        super().__init__(cfg)

        self.encoding_dim = 128

        entity_dim = 64
        message_dim = 32
        
        self.observation_embedding = nn.Embedding(5992, entity_dim)
        self.message_embedding = nn.Embedding(500, message_dim, padding_idx=0)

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

        with torch.no_grad():
            h, w = obs_space["glyphs"].shape if "glyphs" in obs_space else (21, 79)
            dummy_full = torch.zeros(1, entity_dim, h, w)
            out_full_size = self.full_obs_convnet(dummy_full).shape[1]

            hc, wc = obs_space["glyphs_crop"].shape if "glyphs_crop" in obs_space else (9, 9)
            dummy_crop = torch.zeros(1, entity_dim, hc, wc)
            out_crop_size = self.crop_obs_convnet(dummy_crop).shape[1]

            msg_len = obs_space["message"].shape[0] if "message" in obs_space else 256
            dummy_msg = torch.zeros(1, message_dim, msg_len)
            out_msg_size = self.message_cnn_features(dummy_msg).shape[1]
            
            stats_dim = obs_space["blstats"].shape[0]

        self.stats_mlp = nn.Sequential(
            nn.Linear(stats_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        self.message_mlp_head = nn.Sequential(
            nn.Linear(out_msg_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        total_concat_size = out_full_size + out_crop_size + 128 + 64 
        
        self.fully_connected = nn.Sequential(
            nn.Linear(total_concat_size, self.encoding_dim),
            nn.ReLU(),
            nn.Linear(self.encoding_dim, self.encoding_dim),
            nn.ReLU(),
        )

    def forward(self, obs_dict):
        glyphs = obs_dict["glyphs"].long()
        glyphs = glyphs.clamp(0, self.observation_embedding.num_embeddings - 1)
        
        glyphs_crop = obs_dict["glyphs_crop"].long()
        glyphs_crop = glyphs_crop.clamp(0, self.observation_embedding.num_embeddings - 1)
        
        message = obs_dict["message"].long()
        message = message.clamp(0, self.message_embedding.num_embeddings - 1)
        
        stats = obs_dict["blstats"]

        representation = []
        
        g_emb = self.observation_embedding(glyphs).permute(0, 3, 1, 2)
        representation.append(self.full_obs_convnet(g_emb))

        c_emb = self.observation_embedding(glyphs_crop).permute(0, 3, 1, 2)
        representation.append(self.crop_obs_convnet(c_emb))

        m_emb = self.message_embedding(message).permute(0, 2, 1)
        m_feats = self.message_cnn_features(m_emb)
        representation.append(self.message_mlp_head(m_feats))

        representation.append(self.stats_mlp(stats))

        vector = self.fully_connected(torch.cat(representation, dim=-1))
        normalised = nn.functional.normalize(vector, p=2, dim=1)

        return normalised

    def get_out_size(self) -> int:
        return self.encoding_dim
    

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


import torch
from torch import nn
import numpy as np
import gymnasium as gym

from sample_factory.model.encoder import Encoder
from dataset_generation.generate_dataset import transform_blstats, transform_message

class RewardEncoder(Encoder):
    def __init__(self, cfg, obs_space):
        super().__init__(cfg)
        
        self.msg_max_len = obs_space["message"].shape[0] if "message" in obs_space else 256
        message_dim = 32
        
        self.message_embedding = nn.Embedding(500, message_dim, padding_idx=0)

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

        with torch.no_grad():
            dummy_msg = torch.zeros(1, message_dim, self.msg_max_len)
            out_msg_size = self.message_cnn_features(dummy_msg).shape[1]

        dummy_stats = np.zeros(obs_space["blstats"].shape)
        transformed_blstats = transform_blstats(dummy_stats, keys=cfg.blstats_keys)
        stats_dim = transformed_blstats.shape[0]

        self.stats_mlp = nn.Sequential(
            nn.Linear(stats_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        self.message_mlp_head = nn.Sequential(
            nn.Linear(out_msg_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        total_concat_size = 128 + 64 

        self.reward_fn = nn.Sequential(
            nn.ReLU(),
            nn.Linear(total_concat_size, 1),
        )

        self.device = "cuda" if cfg.device == "gpu" else "cpu"
        self.to(self.device)

    def load_state_dict(self, state_dict, strict=False):
        return super().load_state_dict(state_dict, strict=False)

    def _strs_to_tensor(self, msg_strs):
        B = len(msg_strs)
        tensor = torch.zeros((B, self.msg_max_len), dtype=torch.long, device=self.device)
        
        for i, s in enumerate(msg_strs):
            byte_vals = [ord(c) for c in str(s)[:self.msg_max_len]]
            if byte_vals:
                tensor[i, :len(byte_vals)] = torch.tensor(byte_vals, dtype=torch.long, device=self.device)
                
        return tensor

    def forward(self, obs_dict):
        msg_strs = obs_dict["msg_strs"]
        if isinstance(msg_strs, np.ndarray):
            msg_strs = msg_strs.tolist()
            
        message = self._strs_to_tensor(msg_strs)
        message = message.clamp(0, self.message_embedding.num_embeddings - 1)
        
        m_emb = self.message_embedding(message).permute(0, 2, 1)
        m_feats = self.message_cnn_features(m_emb)
        msg_out = self.message_mlp_head(m_feats)

        stats_data = torch.tensor(obs_dict["stats_lists"], device=self.device, dtype=torch.float)
        stats_out = self.stats_mlp(stats_data)

        x = torch.cat([msg_out, stats_out], dim=-1)
        x = self.reward_fn(x)
        
        return x

    def forward_pair(self, obs_pair_dict: list):
        B = len(obs_pair_dict)
        
        msg_strs = np.array([obs_pair["msg_strs"] for obs_pair in obs_pair_dict]).reshape(-1)
        stats_data = np.array([obs_pair["stats_lists"] for obs_pair in obs_pair_dict]).reshape(B * 2, -1)
        
        obs_dict = {
            "msg_strs": msg_strs,
            "stats_lists": stats_data
        }

        x = self.forward(obs_dict)
        
        return x.reshape(B, 2, -1)

    def forward_batch_time(self, obs_dict):
        messages = obs_dict["message"].detach().cpu().numpy()
        blstats = obs_dict["blstats"].detach().cpu().numpy()
        
        B = messages.shape[0]

        msg_strs = []
        stats_lists = []

        for i in range(B):
            msg_strs.append(transform_message(messages[i]))
            stats_lists.append(transform_blstats(blstats[i], keys=self.cfg.blstats_keys))
            
        transformed_dict = {
            "msg_strs": msg_strs,
            "stats_lists": stats_lists
        }
         
        return self.forward(transformed_dict)

    def normalize_obs(obs):
        return obs
    
    def get_out_size(self) -> int:
        return self.encoding_dim