# Grab any free GPUs, or abort if none are available
from utils import setup_free_gpus
setup_free_gpus()

# Set env variables to store LLMs and training data in scratch storage
import os
from dotenv import load_dotenv
load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR")

from typing import Optional
import argparse
import sys
from functools import partial

from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.train import run_rl

import minihack 
import gymnasium as gym

from rl.custom_encoders import MiniHackEncoder
from dataset_generation.data_collection_env import ObsSavingWrapper
from sample_factory.algo.utils.context import global_model_factory
from sample_factory.utils.typing import Config, ObsSpace

# Register minihack encoder
def make_minihack_encoder(cfg: Config, obs_space: ObsSpace):
    return MiniHackEncoder(cfg, obs_space)

# Register minihack env
def make_minihack_env(
    full_env_name: str,
    cfg: Config,
    env_config,
    render_mode: Optional[str] = None,
    evaluation: bool = False,
):
    env = gym.make(full_env_name, render_mode=render_mode)

    if evaluation:
        env = ObsSavingWrapper(
            env, 
            save_dir=os.path.join(WORKING_DIR, cfg.experiment), 
            training_iter=cfg.training_iter
        )

    return env

def register_custom_components(env_name, evaluation=False):
    global_model_factory().register_encoder_factory(MiniHackEncoder)

    partial_minihack_env = partial(make_minihack_env, evaluation=evaluation)
    register_env(env_name, partial_minihack_env)

def custom_env_override_defaults(env, parser):
    """
    Override default hyperparameters for MiniHack.
    """
    # Set train directory and set max training steps
    parser.set_defaults(
        encoder_conv_architecture="minihack",
        num_workers=4,
        num_learners=2,
        train_dir=os.environ.get("DEFAULT_TRAIN_DIR", "./train_dir")
    )
    parser.add_argument("--training_iter", default=0, help="")

def parse_args(argv=None, evaluation=False):
    parser, partial_cfg = parse_sf_args(argv=argv, evaluation=evaluation)
    custom_env_override_defaults(partial_cfg.env, parser)
    final_cfg = parse_full_cfg(parser, argv)

    return final_cfg

def load_latest_checkpoint(cfg):
    checkpoint = os.listdir(cfg.train_dir)[0]
    
def main():
    cfg = parse_args(evaluation=False)
    print("Working directory:", cfg.train_dir)
    register_custom_components(cfg.env, evaluation=False)
    
    status = run_rl(cfg)

    return status

if __name__ == "__main__":
    sys.exit(main())