import sys
import os
import argparse
from functools import partial
from typing import Optional

import gymnasium as gym
import crafter
from dotenv import load_dotenv

from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.train import run_rl
from sample_factory.algo.utils.context import global_model_factory
from sample_factory.utils.typing import Config, ObsSpace

from custom_crafter.encoder import CrafterEncoder
from custom_crafter.env_wrappers import CrafterGymnasiumWrapper, ObsSavingWrapper, EpisodicStatsWrapper
from utils import setup_free_gpus

load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR", "./")

def make_crafter_encoder(cfg: Config, obs_space: ObsSpace):
    return CrafterEncoder(cfg, obs_space)


def make_crafter_env(full_env_name: str, cfg: Config, env_config, render_mode: Optional[str] = None, evaluation: bool = False):
    base_env = crafter.Env()
    env = CrafterGymnasiumWrapper(base_env)

    if evaluation:
        save_dir = os.path.join(WORKING_DIR, cfg.experiment)
        env = ObsSavingWrapper(env, save_dir=save_dir, training_iter=cfg.training_iter)
    else:
        env = EpisodicStatsWrapper(env)

    if cfg.use_reward_model:
        pass # env = MessageWrapper(env)

    return env


def register_custom_components(env_name, evaluation=False):
    global_model_factory().register_encoder_factory(make_crafter_encoder)
    partial_crafter_env = partial(make_crafter_env, evaluation=evaluation)
    register_env(env_name, partial_crafter_env)


def add_extra_params(parser):
    parser.add_argument("--use_reward_model", action="store_true")
    parser.add_argument("--reward_model_path", type=str)
    parser.add_argument("--extrinsic_reward", type=float, default=0.0)
    parser.add_argument("--intrinsic_reward", type=float, default=0.1)
    parser.add_argument("--eps_threshold_quantile", type=float, default=0.5)
    parser.add_argument("--beta_count_exponent", type=float, default=3)
    
    parser.add_argument("--min_gpu_mem", type=float, default=5000)
    parser.add_argument("--max_gpu_usage", type=float, default=50)
    
    parser.add_argument("--training_iter", type=str, default="0", help="Current training iteration for saving files.")
    parser.add_argument("--wandb_mode", type=str, default="offline")


def custom_env_override_defaults(parser):
    parser.set_defaults(
        encoder_conv_architecture="crafter", 
        num_workers=8, 
        num_learners=4, 
        env="",
        train_dir=os.path.join(WORKING_DIR, "./train_dir_crafter")
    )


def parse_args(argv=None, evaluation=False):
    parser, partial_cfg = parse_sf_args(argv=argv, evaluation=evaluation)
    add_extra_params(parser)
    custom_env_override_defaults(parser)
    final_cfg = parse_full_cfg(parser, argv)

    return final_cfg


def main():
    cfg = parse_args(evaluation=False)
    
    if cfg.device == "gpu":
        setup_free_gpus(1, cfg.min_gpu_mem, cfg.max_gpu_usage)
        
    print(f"Working directory: {cfg.train_dir}")
    print(f"Environment: {cfg.env}")
    
    register_custom_components(cfg.env, evaluation=False)
    status = run_rl(cfg)
    
    return status


if __name__ == "__main__":
    sys.exit(main())