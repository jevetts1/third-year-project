from typing import Optional
import argparse
import sys

from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.train import run_rl

import minihack 
import gymnasium as gym

from sample_factory.model.encoder import Encoder
from sample_factory.algo.utils.context import global_model_factory

class MiniHackEncoder(Encoder):
    def __init__(self, cfg):
        super().__init__(cfg)

    def forward(self, obs_dict):
        

def make_minihack_env(full_env_name: str, cfg=None, env_config=None, render_mode: Optional[str] = None):
    return gym.make(full_env_name,render_mode=render_mode)

def register_custom_env_envs(env_name):
    register_env(env_name, make_minihack_env)

def custom_env_override_defaults(env, parser):
    """
    Override default hyperparameters for MiniHack.
    """
    parser.set_defaults(
        encoder_conv_architecture="minihack",
        obs_scale=1,
        
        gamma=0.999,  
        learning_rate=0.0001,
        
        batch_size=1024,
        num_workers=4, 
        num_envs_per_worker=2,
    )

def parse_args(argv=None, evaluation=False):

    parser, partial_cfg = parse_sf_args(argv=argv, evaluation=evaluation)
    custom_env_override_defaults(partial_cfg.env, parser)
    final_cfg = parse_full_cfg(parser, argv)

    return final_cfg

def main():
    """Script entry point."""
    cfg = parse_args()
    register_custom_env_envs(cfg.env)

    
    status = run_rl(cfg)
    return status

if __name__ == "__main__":
    sys.exit(main())