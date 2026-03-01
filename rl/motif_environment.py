import minihack
import gymnasium as gym

import torch
from rl.custom_encoders import RewardEncoder
from dataset_generation.generate_dataset import transform_blstats, transform_message

class IntrinsicRewardWrapper(gym.Wrapper):
    def __init__(
        self, 
        env, 
        model_path,
        cfg,
        blstats_keys, 
        int_coeff=0.1, 
        ext_coeff=0.9,
    ):
        """
        :param env: Environment to wrap.
        :param int_coeff: Intrinsic reward coefficient.
        :param ext_coeff: Extrinsic (environment) reward coefficient. 
        """
        self.env = env
        self.int_coeff = int_coeff
        self.ext_coeff = ext_coeff
        self.blstats_keys = blstats_keys

        dummy_obs, _ = env.reset()

        # Load pretrained reward model 
        self.model = RewardEncoder(cfg, dummy_obs)
        state_dict = torch.load(model_path, map_location=torch.device("cuda" if cfg.device == "gpu" else "cpu"))
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @staticmethod
    def transform_obs(obs, blstats_keys):
        blstats = transform_blstats(obs["blstats"], blstats_keys)
        message = transform_message(obs["message"])
        return {"stats_lists": [blstats], "msg_strs": [message]}

    def step(self, action):
        obs, ext_reward, done, truncated, info = self.env.step(action)

        transformed_obs = self.transform_obs(obs, self.blstats_keys)

        int_reward = self.model.forward(transformed_obs).item()
        reward = self.int_coeff * int_reward + self.ext_coeff * ext_reward

        info["ext_reward"] = ext_reward
        info["int_reward"] = int_reward

        return obs, reward, done, truncated, info