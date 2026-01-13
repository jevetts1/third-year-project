import os
os.environ["TORCH_DISABLE_CUDA_MEMORY_SHARING"] = "1"

from typing import Optional
import argparse
import sys

from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.train import run_rl

import minihack 
import gymnasium as gym

from custom_encoder import MiniHackEncoder
from sample_factory.algo.utils.context import global_model_factory
from sample_factory.utils.typing import Config, ObsSpace

# Register minihack encoder
def make_minihack_encoder(cfg: Config, obs_space: ObsSpace):
    return MiniHackEncoder(cfg, obs_space)

def register_custom_components():
    global_model_factory().register_encoder_factory(MiniHackEncoder)

# Register minihack env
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
        
        batch_size=32,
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
    register_custom_components()

    status = run_rl(cfg)
    return status

if __name__ == "__main__":
    sys.exit(main())