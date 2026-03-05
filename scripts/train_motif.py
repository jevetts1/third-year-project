import sys
import os
import argparse
import pickle
import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import Adam
import numpy as np
from typing import List, Dict, Tuple
from dotenv import load_dotenv

load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR", "./")

import minihack
import gymnasium as gym

from rl.custom_encoders import RewardEncoder, RunningMeanStd

from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from utils import setup_free_gpus
setup_free_gpus()

def add_extra_params(parser):
    parser.set_defaults(
        batch_size=32,
    )
    parser.add_argument("--use_reward_model", type=bool, default=True)
    parser.add_argument("--reward_model_path", type=str)
    parser.add_argument("--extrinsic_reward", type=float, default=0.0)
    parser.add_argument("--intrinsic_reward", type=float, default=0.1)
    parser.add_argument("--eps_threshold_quantile", type=float, default=0.5)

    return parser

def parse_args(argv=None, evaluation=False):
    parser, _ = parse_sf_args(argv=argv, evaluation=evaluation)
    add_extra_params(parser)
    final_cfg = parse_full_cfg(parser, argv)

    return final_cfg

def main():
    cfg = parse_args()

    return 


if __name__ == '__main__':
    sys.exit(main())