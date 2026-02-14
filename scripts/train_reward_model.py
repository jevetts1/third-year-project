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
    with open(os.path.join(WORKING_DIR, cfg.data_dir, "obs_pairs.pkl"), "rb") as f:
        obs_pairs = pickle.load(f)
    
    with open(os.path.join(WORKING_DIR, cfg.data_dir, "preferences.npy"), "rb") as f:
        preferences = torch.from_numpy(np.load(f))

    device = "cuda" if cfg.device == "gpu" else "cpu"

    tot_num_iter = 0
    
    # Start training
    for epoch in range(cfg.epochs):
        train_loss = 0.0
        train_acc = 0.0

        for i in range(0, len(obs_pairs), cfg.batch_size):
            # List of tuples of obs_dicts 
            obs_pair_batch = obs_pairs[i: i+cfg.batch_size]
            # 1D vector of preferences
            pref_batch = preferences[i: i+cfg.batch_size]

            rewards = reward_model.forward(obs_pair_batch).squeeze() # BS x 2

            labels = pref_batch.to(device).type(torch.float) # BS
            labels[torch.where(labels > 1)[0]] = 0.5
            soft_labels = torch.zeros(len(rewards), 2, device=device)

            soft_labels[:, 1] = labels
            soft_labels[:, 0] = 1.0 - labels

            predicted_log_probs = nn.functional.log_softmax(rewards, dim=1)
            loss = loss_fn(predicted_log_probs, soft_labels)

            train_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()   # Perform back-propagation
            optimizer.step()  # Update the weights

            reward_argmax = np.argmax(rewards.detach().cpu().numpy(), axis=1)
            labels = labels.cpu().numpy()
            train_acc += np.mean(reward_argmax[labels != 0.5] == labels[labels != 0.5])
            tot_num_iter += 1
        
        # TODO save metrics to dict to plot later
        print(f"==== Epoch {epoch+1} ====\n"
              f"Iteration {tot_num_iter} "
              f"Training accuracy: {train_acc:.4f}\n"
              f"Iteration {tot_num_iter} "
              f"Train loss: {train_loss:.4f}")



def add_extra_params(parser):
    parser.set_defaults(
        batch_size=32,
    )
    parser.add_argument("--data_dir", type=str, default="river-narrow_annotated_llm", help="Directory containing obs_pairs.pkl and preferences.pkl.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--blstats_keys", nargs="+", type=str, default=None, help="Keys to use in blstats.")
    parser.add_argument("--sent_emb_model", type=str, default="sentence-transformers/sentence-t5-base", help="Name of sentence embedding model.")

    return parser

def parse_args(argv=None, evaluation=False):
    parser, partial_cfg = parse_sf_args(argv=argv, evaluation=evaluation)
    add_extra_params(parser)
    final_cfg = parse_full_cfg(parser, argv)

    return final_cfg


def main():
    """Evaluation entry point."""
    cfg = parse_args()
    train_reward(cfg)
    return


if __name__ == '__main__':
    sys.exit(main())