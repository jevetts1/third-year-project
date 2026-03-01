import sys
import os
import argparse
from functools import partial
from typing import Optional

import gymnasium as gym
import minihack 
from dotenv import load_dotenv

from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.train import run_rl
from sample_factory.algo.utils.context import global_model_factory
from sample_factory.utils.typing import Config, ObsSpace
from sample_factory.utils.utils import log

from rl.custom_encoders import MiniHackEncoder
from rl.motif_environment import IntrinsicRewardWrapper
from dataset_generation.data_collection_env import ObsSavingWrapper
from utils import setup_free_gpus

load_dotenv()
WORKING_DIR = os.environ.get("WORKING_DIR", "./")
setup_free_gpus()

# python -m dataset_generation.train_minihack --env=MiniHack-Room-Ultimate-15x15-v0 --experiment=ultimate-with-reward --train_for_env_steps=1000000 --use_reward_model --reward_model_path=ultimate-15x15_annotated_llm/reward_model.pth --blstats_keys hitpoints score level_number

def make_minihack_encoder(cfg: Config, obs_space: ObsSpace):
    return MiniHackEncoder(cfg, obs_space)

def make_minihack_env(full_env_name: str, cfg: Config, env_config, render_mode: Optional[str] = None, evaluation: bool = False):
    env = gym.make(full_env_name, render_mode=render_mode)

    if cfg.use_reward_model:
        if not cfg.reward_model_path:
            log.warning("use_reward_model is True but no reward_model_path provided! Intrinsic rewards may fail.")

        full_model_path = os.path.join(WORKING_DIR, cfg.reward_model_path)
        
        log.info(f"Wrapping env with IntrinsicRewardWrapper. Path: {full_model_path}")
        env = IntrinsicRewardWrapper(env, 
                                     model_path=full_model_path, 
                                     int_coeff=cfg.intrinsic_reward_coeff, 
                                     ext_coeff=cfg.extrinsic_reward_coeff, 
                                     cfg=cfg,
                                     blstats_keys=cfg.blstats_keys)

    if evaluation:
        save_dir = os.path.join(WORKING_DIR, cfg.experiment)
        env = ObsSavingWrapper(env, save_dir=save_dir, training_iter=cfg.training_iter)

    return env

def register_custom_components(env_name, evaluation=False):
    global_model_factory().register_encoder_factory(MiniHackEncoder)
    partial_minihack_env = partial(make_minihack_env, evaluation=evaluation)
    register_env(env_name, partial_minihack_env)

def add_extra_params(parser):
    parser.add_argument("--use_reward_model", action="store_true", help="If set, uses a trained reward model to provide intrinsic rewards.")
    parser.add_argument("--reward_model_path", type=str, default=None, help="Path to the .pth file containing the trained reward model weights.")
    parser.add_argument("--intrinsic_reward_coeff", type=float, default=0.1, help="Coefficient for the intrinsic reward signal.")
    parser.add_argument("--extrinsic_reward_coeff", type=float, default=1.0, help="Coefficient for the extrinsic (environment) reward signal.")
    parser.add_argument("--training_iter", type=str, default="0", help="Current training iteration for saving files.")
    parser.add_argument("--blstats_keys", nargs="+", type=str, default=None, help="Keys to use in blstats processing.")
    parser.add_argument("--sent_emb_model", type=str, default="sentence-transformers/sentence-t5-base", help="Name of sentence embedding model.")

def custom_env_override_defaults(parser):
    parser.set_defaults(encoder_conv_architecture="minihack", num_workers=2, num_learners=1, train_dir=os.environ.get("DEFAULT_TRAIN_DIR", "./train_dir"))

def parse_args(argv=None, evaluation=False):
    parser, partial_cfg = parse_sf_args(argv=argv, evaluation=evaluation)
    add_extra_params(parser)
    custom_env_override_defaults(parser)
    final_cfg = parse_full_cfg(parser, argv)

    return final_cfg

def main():
    cfg = parse_args(evaluation=False)
    print(f"Working directory: {cfg.train_dir}")
    print(f"Environment: {cfg.env}")
    register_custom_components(cfg.env, evaluation=False)
    status = run_rl(cfg)
    
    return status

if __name__ == "__main__":
    sys.exit(main())