import sys
import os
import argparse
import pickle
import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import Adam
from typing import List, Dict, Tuple
from dotenv import load_dotenv

load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR")

import minihack
import gymnasium as gym

from rl.custom_encoders import RewardEncoder

from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from utils import setup_free_gpus
setup_free_gpus()

def train_reward(cfg):                                
    dummy_env = gym.make(cfg.env)
    dummy_obs, _ = dummy_env.reset()

    reward_model = RewardEncoder(cfg, dummy_obs)

    optimizer = torch.optim.Adam(reward_model.parameters(), lr=cfg.lr)
    loss_fn = lambda logprobs, target: -(target * logprobs).sum() / logprobs.shape[0]

    # Get annotated data

def add_extra_params(parser):    
    parser.add_argument("--env_name", type=str, default="MiniHack-River-v0", help="Gymnasium environment ID for model initialisation.")
    parser.add_argument("--data_dir", type=str, default="river_annotated_random", help="Directory containing obs_pairs.pkl and preferences.pkl.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training.")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--blstats_keys", nargs="+", type=list, default=None, help="Keys to use in blstats.")
    return parser.parse_args()

def parse_args(argv=None, evaluation=False):
    parser, partial_cfg = parse_sf_args(argv=argv, evaluation=evaluation)
    add_extra_params(parser)
    final_cfg = parse_full_cfg(parser, argv)

    return final_cfg


def main():
    """Evaluation entry point."""
    cfg = parse_args()
    return


if __name__ == '__main__':
    sys.exit(main())